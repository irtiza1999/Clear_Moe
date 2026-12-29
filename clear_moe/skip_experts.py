"""
Experts that skip work: each token runs through one expert holding a fraction of the FFN's neurons.

Unlike ClearMoEFFN, fc1 and fc2 are both reduced, so the arithmetic falls with the fraction of neurons kept.
Experts choose their own neurons and may share some. Everything is fitted in closed form on calibration tokens:

  1. cluster the tokens by which neurons they use
  2. per expert: keep the neurons with the largest output variance, refit fc2 by ridge regression towards the
     original weights (the mean of the dropped neurons moves into the bias)
  3. reassign each token to the expert with the smallest error; repeat
  4. router: ridge regression from the FFN input to the error of every expert
  5. refit the experts on the tokens that the router sends them

num_experts=1 is static pruning with the same refit, the control that routing has to beat.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipExpertFFN(nn.Module):
    """
    dispatch="grouped":  tokens go to their best expert; needs one GPU-to-CPU sync for the group sizes.
    dispatch="capacity": every expert takes the same number of tokens; no sync, but the expert of a token
                         depends on the other tokens in the batch.
    dispatch="batched":  one sort by best expert, equal blocks, all experts in one batched multiplication; no sync.
                         Tokens beyond an expert's block go to the next one, so the router is fitted to balance the load.
    """

    def __init__(self, w1, b1, w2, b2, act, router_w=None, router_b=None, dispatch="grouped"):
        super().__init__()
        for name, value in dict(w1=w1, b1=b1, w2=w2, b2=b2, router_w=router_w, router_b=router_b).items():
            self.register_buffer(name, None if value is None else value.contiguous())  # w1 (E,m,d)  w2 (E,d,m)
        self.act, self.dispatch, self.num_experts = act, dispatch, len(w1)

    def expert(self, e, x):
        return F.linear(self.act(F.linear(x, self.w1[e], self.b1[e])), self.w2[e], self.b2[e])

    def scores(self, x):
        return F.linear(x, self.router_w, self.router_b)

    def _equal_groups(self, scores):
        """Permutation of the tokens in which each expert owns an equal contiguous block (the last takes the rest)."""
        n, E = scores.shape
        left, parts = torch.arange(n, device=scores.device), []
        for e in range(E - 1):
            s = scores[left]
            order = (s[:, e] - s[:, e + 1:].amax(1)).argsort(descending=True)
            parts.append(left[order[: n // E]])
            left = left[order[n // E:]]
        return torch.cat(parts + [left])

    def forward(self, x):
        shape, x = x.shape, x.reshape(-1, x.shape[-1])
        n, E = len(x), self.num_experts
        if E == 1:
            return self.expert(0, x).reshape(shape)
        scores = self.scores(x)
        if self.dispatch == "batched":
            order, size = scores.argmax(1).argsort(), -(-n // E)
            blocks = F.pad(order, (0, size * E - n))  # filler tokens, dropped again below
            h = self.act(torch.baddbmm(self.b1[:, None], x[blocks].view(E, size, -1), self.w1.transpose(1, 2)))
            y = torch.baddbmm(self.b2[:, None], h, self.w2.transpose(1, 2)).flatten(0, 1)[:n]
            return torch.empty_like(x).index_copy_(0, order, y).reshape(shape)
        if self.dispatch == "capacity":
            order, counts = self._equal_groups(scores), [n // E] * (E - 1) + [n - n // E * (E - 1)]
        else:
            label = scores.argmax(1)
            order, counts = label.argsort(), torch.bincount(label, minlength=E).tolist()
        y = torch.cat([self.expert(e, part) for e, part in enumerate(x[order].split(counts)) if counts[e]])
        return torch.empty_like(x).index_copy_(0, order, y).reshape(shape)


def _fit_expert(z, y, w2, m, ridge):
    """Neurons, output weights and bias of one expert for tokens with activations z and dense outputs y."""
    zm, ym = z.mean(0), y.mean(0)
    keep = ((z - zm).pow(2).mean(0) * w2.pow(2).sum(0)).topk(m).indices.sort().values
    zc, prior = (z[:, keep] - zm[keep]).double(), w2[:, keep].T.double()
    A = zc.T @ zc
    lam = ridge * A.diagonal().mean() + 1e-8
    A.diagonal().add_(lam)
    w = torch.linalg.solve(A, zc.T @ (y - ym).double() + lam * prior).T.to(z.dtype)
    return keep, w, ym - w @ zm[keep]


def _balance(scores, steps=300):
    """Offsets that make the best-expert groups of these tokens about equally large."""
    E, offset = scores.shape[1], torch.zeros(scores.shape[1], device=scores.device)
    unit = scores.std()
    for i in range(steps):
        load = torch.bincount((scores + offset).argmax(1), minlength=E) / len(scores)
        offset -= unit * 0.5 * (1 - i / steps) * (load * E - 1).clamp(-1, 1)
    return offset


def _kmeans(f, k, iters=20):
    c = f[torch.randperm(len(f), device=f.device)[:k]]
    for _ in range(iters):
        label = torch.cdist(f, c).argmin(1)
        c = torch.stack([f[label == j].mean(0) if (label == j).any() else f[torch.randint(len(f), (1,), device=f.device)[0]] for j in range(k)])
    return torch.cdist(f, c).argmin(1)


@torch.no_grad()
def fit_skip_experts(ffn, x, num_experts=4, keep=0.25, ridge=0.1, iters=5, dispatch="grouped"):
    """
    Args:
        ffn: module with fc1, act and fc2.
        x:   (N, d) calibration inputs of this FFN, on the device to fit on.
    Returns:
        SkipExpertFFN, info dict (relative error, share of tokens routed to their best expert, group sizes)
    """
    z = ffn.act(ffn.fc1(x))
    y, w2 = ffn.fc2(z), ffn.fc2.weight
    E, m = num_experts, int(round(keep * z.shape[1]))
    everyone = torch.arange(len(x), device=x.device)

    def fit(labels):
        groups = [everyone if E == 1 else (labels == e).nonzero()[:, 0] for e in range(E)]
        return [_fit_expert(z[g], y[g], w2, m, ridge) if len(g) >= 64 else _fit_expert(z, y, w2, m, ridge) for g in groups]

    def errors(experts):
        return torch.stack([(y - z[:, k] @ w.T - b).pow(2).sum(1) for k, w, b in experts], 1)

    total, info, router = (y - y.mean(0)).pow(2).sum(1).mean(), {}, (None, None)
    if E == 1:
        experts = fit(None)
        info["error"] = (errors(experts).mean() / total).item()
    else:
        use = (z - z.mean(0)).abs() * w2.norm(dim=0)
        use = use @ torch.pca_lowrank(use - use.mean(0), q=32)[2]
        labels = _kmeans(use, E)
        for _ in range(iters):
            experts = fit(labels)
            labels = errors(experts).argmin(1)
        err = errors(experts)
        # scale each token by its dense output so that a few large tokens do not dominate the router
        target = -(err / (y - y.mean(0)).pow(2).sum(1, keepdim=True).clamp_min(1e-6 * total))
        target = target - target.mean(1, keepdim=True)
        xm, tm = x.mean(0), target.mean(0)
        xc = (x - xm).double()
        A = xc.T @ xc
        A.diagonal().add_(1e-3 * A.diagonal().mean())
        rw = torch.linalg.solve(A, xc.T @ (target - tm).double()).T.to(x.dtype)
        router = (rw, tm - rw @ xm)
        if dispatch == "batched":
            router = (rw, router[1] + _balance(F.linear(x, *router)))
        module = SkipExpertFFN(torch.zeros(E, 1, 1), None, None, None, ffn.act, *router, dispatch=dispatch)
        info["oracle_error"] = (err.min(1).values.mean() / total).item()
        if dispatch == "capacity":
            perm = torch.randperm(len(x), device=x.device)  # calibration tokens arrive image by image
            order = perm[module._equal_groups(module.scores(x[perm]))]
            routed = torch.empty_like(labels)
            routed[order] = (torch.arange(len(x), device=x.device) // (len(x) // E)).clamp_max(E - 1)
        else:
            routed = module.scores(x).argmax(1)
        info["router_acc"] = (routed == labels).float().mean().item()
        experts = fit(routed)
        info["error"] = (errors(experts).gather(1, routed[:, None]).mean() / total).item()
        info["load"] = (torch.bincount(routed, minlength=E) / len(x)).tolist()
    k, w, b = (torch.stack(v) for v in zip(*experts))
    fc1 = ffn.fc1
    return SkipExpertFFN(fc1.weight[k], fc1.bias[k], w, b, ffn.act, *router, dispatch=dispatch).to(x.device), info
