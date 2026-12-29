"""
CLEAR-MoE Baselines — Simple extraction methods for ablation study.

Configurations of the decomposition ablation (experiments/run_ablation.py):

  D0: Original dense model (no extraction)
  D1: Shared low-rank basis only; no residual experts (SVD-only)
  D2: Disjoint experts, random neuron groups, random routing
  D3: Shared basis + full residual; no routing (exact reconstruction of dense)
  D4: Shared basis + residual experts fitted on random token groups, random routing
  D5: Shared basis + k-means residual experts, random routing
  D6: Shared basis + k-means residual experts, learned router; last-half layers
  D7: Disjoint experts, k-means neuron groups, learned router (MoEfication-style)
  D8: As D6, with layers chosen by the composite score
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans

from clear_moe.extraction import low_rank_linear

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# D1: SVD-only baseline (shared basis, no experts, no routing)
# ──────────────────────────────────────────────────────────────────────

class SVDOnlyFFN(nn.Module):
    """
    Replace FFN fc2 with its rank-r SVD approximation.
    fc1 is kept dense. No experts, no routing.
    Output: fc2_approx(act(fc1(x)))
    """

    def __init__(
        self,
        shared_weight_1: torch.Tensor,
        shared_bias_1: Optional[torch.Tensor],
        shared_U: torch.Tensor,
        shared_S: torch.Tensor,
        shared_V: torch.Tensor,
        activation_fn: nn.Module,
        fc2_bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        hidden_dim = shared_weight_1.shape[1]
        intermediate_dim = shared_weight_1.shape[0]

        self.fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=shared_bias_1 is not None)
        self.fc1.weight = nn.Parameter(shared_weight_1)
        if shared_bias_1 is not None:
            self.fc1.bias = nn.Parameter(shared_bias_1)

        # fc2 approximated as U @ diag(S) @ V, plus the original bias
        self.fc2 = low_rank_linear(shared_U * shared_S, shared_V, fc2_bias)

        self.act = activation_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


# ──────────────────────────────────────────────────────────────────────
# D2: Disjoint experts without shared basis (cluster entire fc1+fc2)
# ──────────────────────────────────────────────────────────────────────

class DisjointExpertFFN(nn.Module):
    """
    Split the FFN into E disjoint experts using k-means cluster centroids.
    Each expert handles a subset of neurons (MoEfication-style).
    No shared basis.
    """

    def __init__(
        self,
        expert_fc1_weights: List[torch.Tensor],
        expert_fc1_biases: List[Optional[torch.Tensor]],
        expert_fc2_weights: List[torch.Tensor],
        expert_fc2_biases: List[Optional[torch.Tensor]],
        activation_fn: nn.Module,
        router: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.num_experts = len(expert_fc1_weights)
        self.act = activation_fn
        self.router = router

        self.expert_fc1s = nn.ModuleList()
        self.expert_fc2s = nn.ModuleList()

        for e in range(self.num_experts):
            w1 = expert_fc1_weights[e]
            b1 = expert_fc1_biases[e]
            w2 = expert_fc2_weights[e]
            b2 = expert_fc2_biases[e]

            fc1 = nn.Linear(w1.shape[1], w1.shape[0], bias=b1 is not None)
            fc1.weight = nn.Parameter(w1)
            if b1 is not None:
                fc1.bias = nn.Parameter(b1)

            fc2 = nn.Linear(w2.shape[1], w2.shape[0], bias=b2 is not None)
            fc2.weight = nn.Parameter(w2)
            if b2 is not None:
                fc2.bias = nn.Parameter(b2)

            self.expert_fc1s.append(fc1)
            self.expert_fc2s.append(fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])

        if self.router is None:
            raise RuntimeError("DisjointExpertFFN needs a router: set module.router before inference")
        indices = self.router(flat)[0]
        if indices.dim() > 1:
            indices = indices[:, 0]
        out = torch.zeros(flat.shape[0], self.expert_fc2s[0].out_features,
                          device=flat.device, dtype=flat.dtype)
        for e in range(self.num_experts):
            mask = (indices == e)
            if mask.any():
                out[mask] = self.expert_fc2s[e](self.act(self.expert_fc1s[e](flat[mask])))

        return out.reshape(*shape[:-1], -1)


# ──────────────────────────────────────────────────────────────────────
# D3: Shared basis + single global residual, no routing
# ──────────────────────────────────────────────────────────────────────

class SharedBasisGlobalResidualFFN(nn.Module):
    """Shared basis + one global residual applied to ALL tokens. No routing."""

    def __init__(
        self,
        shared_weight_1: torch.Tensor,
        shared_bias_1: Optional[torch.Tensor],
        shared_U: torch.Tensor,
        shared_S: torch.Tensor,
        shared_V: torch.Tensor,
        global_residual: torch.Tensor,
        activation_fn: nn.Module,
        fc2_bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        hidden_dim = shared_weight_1.shape[1]
        intermediate_dim = shared_weight_1.shape[0]

        self.fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=shared_bias_1 is not None)
        self.fc1.weight = nn.Parameter(shared_weight_1)
        if shared_bias_1 is not None:
            self.fc1.bias = nn.Parameter(shared_bias_1)

        W_shared = shared_U @ torch.diag(shared_S) @ shared_V
        W_full = W_shared + global_residual
        self.fc2 = nn.Linear(intermediate_dim, hidden_dim, bias=fc2_bias is not None)
        self.fc2.weight = nn.Parameter(W_full)
        if fc2_bias is not None:
            self.fc2.bias = nn.Parameter(fc2_bias.clone())

        self.act = activation_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


# ──────────────────────────────────────────────────────────────────────
# Extraction functions for each baseline
# ──────────────────────────────────────────────────────────────────────

def extract_svd_only(
    fc1_weight: torch.Tensor,
    fc1_bias: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    shared_basis_rank: int,
    activation_fn: nn.Module,
    fc2_bias: Optional[torch.Tensor] = None,
) -> SVDOnlyFFN:
    """D1: Truncated SVD of fc2 only. No experts."""
    U, S, Vh = torch.linalg.svd(fc2_weight.float(), full_matrices=False)
    return SVDOnlyFFN(
        shared_weight_1=fc1_weight.clone(),
        shared_bias_1=fc1_bias.clone() if fc1_bias is not None else None,
        shared_U=U[:, :shared_basis_rank],
        shared_S=S[:shared_basis_rank],
        shared_V=Vh[:shared_basis_rank, :],
        activation_fn=activation_fn,
        fc2_bias=fc2_bias,
    )


def balanced_neuron_groups(fc1_weight: torch.Tensor, num_groups: int, seed: int) -> np.ndarray:
    """
    k-means over fc1 rows with equal group sizes.

    Plain k-means on these weights is degenerate (most neurons land in one group), so
    neurons are matched to centroids with a fixed capacity per centroid.
    """
    rows = fc1_weight.float().numpy()
    rows = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-8)
    centers = MiniBatchKMeans(n_clusters=num_groups, n_init=5, random_state=seed).fit(rows).cluster_centers_
    slots = np.arange(len(rows)) % num_groups  # capacity: len(rows) / num_groups each
    cost = ((rows[:, None] - centers[None]) ** 2).sum(-1)[:, slots]
    row, col = linear_sum_assignment(cost)
    groups = np.empty(len(rows), dtype=np.int64)
    groups[row] = slots[col]
    return groups


def extract_disjoint_experts(
    fc1_weight: torch.Tensor,
    fc1_bias: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    fc2_bias: Optional[torch.Tensor],
    activations: torch.Tensor,
    num_experts: int,
    activation_fn: nn.Module,
    random_grouping: bool = False,
    seed: int = 42,
) -> Tuple[DisjointExpertFFN, np.ndarray]:
    """
    D2/D7: Disjoint expert extraction without shared basis.

    Partitions neurons into E equal disjoint groups (MoEfication-style).
    Each expert has a subset of fc2 columns and corresponding fc1 rows.

    The module has no router yet. The returned labels give, for each calibration token,
    the group that contributes most to the FFN output; fit a router on them (or use
    RandomRouter) and assign it to module.router.

    Args:
        random_grouping: If True, group neurons randomly instead of by k-means.
        seed: Random seed for k-means and random grouping.
    """
    intermediate_dim = fc1_weight.shape[0]
    if random_grouping:
        groups = np.random.RandomState(seed).permutation(np.arange(intermediate_dim) % num_experts)
    else:
        groups = balanced_neuron_groups(fc1_weight, num_experts, seed)

    index = [torch.from_numpy(np.flatnonzero(groups == e)) for e in range(num_experts)]
    module = DisjointExpertFFN(
        expert_fc1_weights=[fc1_weight[i].clone() for i in index],
        expert_fc1_biases=[fc1_bias[i].clone() if fc1_bias is not None else None for i in index],
        expert_fc2_weights=[fc2_weight[:, i].clone() for i in index],
        expert_fc2_biases=[fc2_bias.clone() if fc2_bias is not None else None for _ in index],
        activation_fn=activation_fn,
    )

    labels = []
    with torch.no_grad():
        for x in activations.float().split(8192):
            z = activation_fn(nn.functional.linear(x, fc1_weight.float(), None if fc1_bias is None else fc1_bias.float()))
            contribution = [(z[:, i] @ fc2_weight[:, i].float().T).norm(dim=1) for i in index]
            labels.append(torch.stack(contribution, 1).argmax(1))
    return module, torch.cat(labels).numpy()


def extract_global_residual(
    fc1_weight: torch.Tensor,
    fc1_bias: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    shared_basis_rank: int,
    activation_fn: nn.Module,
    fc2_bias: Optional[torch.Tensor] = None,
) -> SharedBasisGlobalResidualFFN:
    """D3: Shared basis + global residual (mean residual), no routing."""
    U, S, Vh = torch.linalg.svd(fc2_weight.float(), full_matrices=False)
    W_shared = U[:, :shared_basis_rank] @ torch.diag(S[:shared_basis_rank]) @ Vh[:shared_basis_rank, :]
    global_residual = fc2_weight.float() - W_shared

    return SharedBasisGlobalResidualFFN(
        shared_weight_1=fc1_weight.clone(),
        shared_bias_1=fc1_bias.clone() if fc1_bias is not None else None,
        shared_U=U[:, :shared_basis_rank],
        shared_S=S[:shared_basis_rank],
        shared_V=Vh[:shared_basis_rank, :],
        global_residual=global_residual,
        activation_fn=activation_fn,
        fc2_bias=fc2_bias,
    )
