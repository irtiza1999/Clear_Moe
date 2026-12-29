"""
CLEAR-MoE FFN Module and Builder.

ClearMoEFFN: drop-in replacement for a ViT FFN block.

Architecture:
    z          = activation(shared_fc1(x))
    shared_out = shared_fc2(z)           # low-rank SVD approx of original fc2
    idx, w     = router(x)               # one expert, or several with weights
    residual   = sum_k w_k * expert_fc2s[idx_k](z)
    output     = shared_out + residual

build_moe_modules_from_expertized: factory that creates a ClearMoEFFN for
each expertized layer using pre-fitted routers.  Returns a dict compatible
with models.replace_ffn_with_moe.
"""
import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

from clear_moe.extraction import ExpertizedLayer, low_rank_linear

logger = logging.getLogger(__name__)


class ClearMoEFFN(nn.Module):
    """
    Shared-basis + routed-residual MoE FFN, self-contained replacement for a ViT FFN.

    Shared fc1 is applied to ALL tokens (no routing at fc1).
    Per-expert fc2 residuals are applied only to each token's assigned expert cluster.
    The router is called with grad disabled — only used for inference-time dispatch.
    """

    def __init__(
        self,
        shared_fc1: nn.Linear,
        shared_fc2: nn.Module,
        expert_fc2s: nn.ModuleList,
        router: nn.Module,
        activation_fn: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.shared_fc1 = shared_fc1
        self.shared_fc2 = shared_fc2
        self.expert_fc2s = expert_fc2s
        self.router = router
        self.activation = activation_fn or nn.GELU()
        self.num_experts = len(expert_fc2s)

        # Freeze shared basis — only router parameters are updated during fitting.
        for p in self.shared_fc1.parameters():
            p.requires_grad = False
        for p in self.shared_fc2.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x_flat = x.reshape(-1, x.shape[-1])  # (N, D_hidden)

        # Shared path — identical for every token.
        z = self.activation(self.shared_fc1(x_flat))  # (N, D_inter)
        out = self.shared_fc2(z)                      # (N, D_hidden)

        # Route tokens (no grad; tolerates 3- or 4-value router returns).
        with torch.no_grad():
            router_out = self.router(x_flat)
            idx, weights = router_out[0].long(), router_out[1]

        if idx.dim() > 1 and idx.shape[1] > 1:
            # Several experts per token: one (token, expert, weight) entry per active pair.
            # Routers mark unused experts with weight 0 (e.g. AdaptiveRouter on confident tokens).
            tokens, slot = (weights > 0).nonzero(as_tuple=True)
            experts, scale = idx[tokens, slot], weights[tokens, slot].unsqueeze(-1).to(z.dtype)
        else:
            tokens, experts, scale = None, idx.reshape(-1), None

        # Grouped dispatch: sort by expert, then one matmul per contiguous block.
        order = torch.argsort(experts, stable=True)
        counts = torch.bincount(experts, minlength=self.num_experts).tolist()
        for e, group in enumerate(order.split(counts)):
            if counts[e] == 0:
                continue
            rows = group if tokens is None else tokens[group]
            residual = self.expert_fc2s[e](z[rows])
            out.index_add_(0, rows, residual if scale is None else residual * scale[group])

        return out.reshape(shape)


def assemble_moe_ffn(exp: ExpertizedLayer, router: nn.Module, activation_fn: nn.Module) -> ClearMoEFFN:
    """Assemble a ClearMoEFFN from extracted weights and a router."""
    dtype = exp.shared_basis_U.dtype
    shared_fc1 = nn.Linear(exp.hidden_dim, exp.intermediate_dim, bias=True)
    shared_fc1.weight.data.copy_(exp.shared_weight_1.to(dtype))
    if exp.shared_bias_1 is not None:
        shared_fc1.bias.data.copy_(exp.shared_bias_1.to(dtype))
    else:
        nn.init.zeros_(shared_fc1.bias)

    # The fc2 bias lives in the experts, so the shared path has none.
    shared_fc2 = low_rank_linear(exp.shared_basis_U * exp.shared_basis_S, exp.shared_basis_V)
    expert_fc2s = nn.ModuleList(
        low_rank_linear(U.to(dtype), V.to(dtype), b.to(dtype))
        for (U, V), b in zip(exp.expert_factors_2, exp.expert_biases_2)
    )
    return ClearMoEFFN(shared_fc1, shared_fc2, expert_fc2s, router, activation_fn)


def build_moe_modules_from_expertized(
    expertized: Dict[str, ExpertizedLayer],
    routers: Dict[str, nn.Module],
    base_model: nn.Module,
    config: dict,
) -> Dict[str, nn.Module]:
    """
    Build one ClearMoEFFN per expertized layer.

    Args:
        expertized: Dict[layer_name -> ExpertizedLayer] from extract_all_experts.
        routers:    Dict[layer_name -> router nn.Module] from fit_all_routers.
        base_model: Original pretrained model (used to detect activation function).
        config:     Experiment config dict (unused beyond logging for now).

    Returns:
        Dict[layer_name -> ClearMoEFFN] ready for replace_ffn_with_moe.
    """
    from clear_moe.extraction import _detect_activation, _get_module

    modules: Dict[str, nn.Module] = {}

    for name, exp in expertized.items():
        if name not in routers:
            logger.warning(f"No router for {name} — skipping")
            continue

        # ── Activation function ──────────────────────────────────────────
        try:
            original_ffn = _get_module(base_model, name)
            act_fn = _detect_activation(original_ffn)
        except Exception:
            act_fn = nn.GELU()

        moe_ffn = assemble_moe_ffn(exp, routers[name], act_fn)
        modules[name] = moe_ffn
        logger.info(
            f"Built ClearMoEFFN for {name}: "
            f"E={exp.num_experts}, shared rank={exp.shared_rank}, expert rank={exp.expert_rank}"
        )

    return modules
