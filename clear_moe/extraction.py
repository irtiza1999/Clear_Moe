"""
CLEAR-MoE Extraction — Shared-basis + residual expert decomposition.

Core novelty: instead of creating disjoint experts (as in Berisha et al.),
we preserve a common dense subspace (shared basis) and route only the
residual specialization. This preserves shared visual structure and reduces
parameter inflation.

Algorithm:
1. Cluster calibration activations into E groups via KMeans
2. Compute shared basis via truncated SVD of the full weight matrix
3. For each cluster, fit a rank-q residual expert to what the shared basis misses
   on that cluster's own tokens (closed-form least squares, see fit_cluster_residuals)
4. Build MoE FFN: output = shared_basis(z) + router_weight * expert_e(z)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans, MiniBatchKMeans
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class ExpertizedLayer:
    """
    Result of expert extraction for a single FFN layer.

    Contains the shared basis, per-expert residual weights, and
    cluster assignments from calibration data.
    """
    layer_name: str
    num_experts: int

    # Shared basis components (from SVD)
    shared_basis_U: torch.Tensor        # (d_out, rank)
    shared_basis_S: torch.Tensor        # (rank,)
    shared_basis_V: torch.Tensor        # (rank, d_in)

    # Per-expert residual weights
    expert_weights_1: List[torch.Tensor]   # List of (intermediate, d_in) — fc1 residuals
    expert_biases_1: List[torch.Tensor]    # List of (intermediate,) — fc1 bias residuals
    expert_weights_2: List[torch.Tensor]   # List of (d_out, intermediate) — fc2 residuals
    expert_biases_2: List[torch.Tensor]    # List of (d_out,) — fc2 bias residuals

    # Cluster info
    cluster_labels: np.ndarray             # (N,) calibration token cluster assignments
    cluster_centers: np.ndarray            # (E, D) cluster centroids

    # Shared components for layer 1 (usually not decomposed but shared)
    shared_weight_1: Optional[torch.Tensor] = None  # (intermediate, d_in)
    shared_bias_1: Optional[torch.Tensor] = None    # (intermediate,)

    # Metadata
    hidden_dim: int = 0
    intermediate_dim: int = 0
    shared_rank: int = 0
    reconstruction_error: float = 0.0

    # Factors (U, V) of each residual expert: expert_weights_2[e] = U @ V
    expert_rank: int = 0
    expert_factors_2: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None


def fit_cluster_residuals(
    W_residual: torch.Tensor,
    bias: torch.Tensor,
    residual_out: torch.Tensor,
    labels: np.ndarray,
    num_experts: int,
    rank: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Fit one rank-`rank` residual expert per token cluster.

    For cluster e this minimises, over rank-q matrices W_e and biases b_e,
        sum_{i in C_e} || (W_residual z_i + bias) - (W_e z_i + b_e) ||^2
    The solution is PCA of the residual outputs W_residual z_i: with U_e the top-q
    principal directions and mu_e the cluster mean of those outputs,
        W_e = U_e U_e^T W_residual,   b_e = bias + (I - U_e U_e^T) mu_e.
    Experts of different clusters therefore span different output directions.

    Args:
        W_residual: (d_out, d_inter) fc2 weight minus the shared basis
        bias: (d_out,) fc2 bias
        residual_out: (N, d_out) W_residual applied to the calibration tokens
        labels: (N,) cluster of each token
        rank: rank q of each expert

    Returns:
        One (U_e, U_e^T W_residual, b_e) per expert
    """
    experts = []
    for e in range(num_experts):
        mask = torch.from_numpy(np.asarray(labels) == e)
        if not mask.any():
            logger.warning(f"  Expert {e} has no assigned tokens; fitting it on all tokens")
            mask = torch.ones_like(mask)
        out = residual_out[mask].double()
        mean = out.mean(0)
        centred = out - mean
        _, vecs = torch.linalg.eigh(centred.T @ centred)
        U = vecs[:, -rank:].flip(-1)
        b = bias.double() + mean - U @ (U.T @ mean)
        experts.append((U.float(), (U.T @ W_residual.double()).float(), b.float()))
    return experts


def low_rank_linear(U: torch.Tensor, V: torch.Tensor, bias: Optional[torch.Tensor] = None) -> nn.Module:
    """
    Module computing (U @ V) z + bias, factorised whenever that needs fewer multiplications.
    """
    d_out, rank = U.shape
    d_in = V.shape[1]
    has_bias = bias is not None
    if rank * (d_in + d_out) >= d_in * d_out:
        layer = nn.Linear(d_in, d_out, bias=has_bias)
        layer.weight.data.copy_(U @ V)
        last = layer
    else:
        first, last = nn.Linear(d_in, rank, bias=False), nn.Linear(rank, d_out, bias=has_bias)
        first.weight.data.copy_(V)
        last.weight.data.copy_(U)
        layer = nn.Sequential(first, last)
    if has_bias:
        last.bias.data.copy_(bias)
    return layer


def extract_experts(
    model: nn.Module,
    layer_name: str,
    activations: torch.Tensor,
    num_experts: int = 4,
    shared_basis_rank: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    expert_rank: Optional[int] = None,
    random_grouping: bool = False,
    seed: int = 42,
) -> ExpertizedLayer:
    """
    Extract shared-basis + residual experts from a single FFN layer.

    Steps:
    1. Get the FFN weight matrices (fc1, fc2 or equivalent)
    2. Cluster calibration activations to define expert groups
    3. Compute shared basis via truncated SVD
    4. Compute per-expert residual weights

    Args:
        model: Pretrained model
        layer_name: Dot-separated name of the FFN layer
        activations: (N, D) calibration activations for this layer
        num_experts: Number of experts to extract
        shared_basis_rank: Rank for shared basis SVD (None = auto: 50% of min dim)
        device: Torch device for computation
        expert_rank: Rank of each residual expert (None = half the shared rank)
        random_grouping: Group tokens at random instead of by k-means (ablation D4)
        seed: Random seed of the k-means clustering

    Returns:
        ExpertizedLayer with all decomposition results
    """
    logger.info(f"Extracting experts for {layer_name} (E={num_experts})")

    # 1. Get FFN weight matrices
    ffn_module = _get_module(model, layer_name)
    fc1_weight, fc1_bias, fc2_weight, fc2_bias = _get_ffn_weights(ffn_module)

    hidden_dim = fc1_weight.shape[1]     # d_in
    intermediate_dim = fc1_weight.shape[0]  # d_intermediate

    logger.info(f"  FFN dims: {hidden_dim} -> {intermediate_dim} -> {fc2_weight.shape[0]}")

    # 2. Cluster activations
    act_np = activations.float().numpy()
    if act_np.shape[0] > 10000:
        # Subsample for clustering
        indices = np.random.choice(act_np.shape[0], 10000, replace=False)
        act_cluster = act_np[indices]
    else:
        act_cluster = act_np

    logger.info(f"  Clustering {act_cluster.shape[0]} activations into {num_experts} groups")

    kmeans = MiniBatchKMeans(
        n_clusters=num_experts,
        batch_size=min(1024, act_cluster.shape[0]),
        n_init=5,
        random_state=seed,
    )
    cluster_labels = kmeans.fit_predict(act_cluster)
    cluster_centers = kmeans.cluster_centers_

    # Get labels for all activations
    all_labels = kmeans.predict(act_np)
    if random_grouping:
        all_labels = np.random.permutation(np.arange(len(act_np)) % num_experts)

    # Log cluster distribution
    for e in range(num_experts):
        count = (all_labels == e).sum()
        logger.info(f"  Expert {e}: {count} tokens ({100 * count / len(all_labels):.1f}%)")

    # 3. Compute shared basis via truncated SVD of fc2
    # This shared path maps the FFN intermediate activation back to hidden dim.
    if shared_basis_rank is None:
        shared_basis_rank = min(hidden_dim, intermediate_dim) // 2

    logger.info(f"  Computing shared basis (rank={shared_basis_rank})")

    # SVD on fc2 weight matrix
    U, S, Vh = torch.linalg.svd(fc2_weight.float(), full_matrices=False)

    # Truncate to shared_basis_rank
    U_shared = U[:, :shared_basis_rank]       # (hidden, rank)
    S_shared = S[:shared_basis_rank]           # (rank,)
    V_shared = Vh[:shared_basis_rank, :]       # (rank, intermediate)

    # Shared basis approximation of fc2: U_shared @ diag(S_shared) @ V_shared
    W_shared = U_shared @ torch.diag(S_shared) @ V_shared  # (hidden, intermediate)

    # Weight reconstruction error for fc2 (fraction of weight energy NOT captured by shared basis).
    # This is purely a weight-space metric; do not conflate with activation-space SVD energy.
    fc2_norm = fc2_weight.float().norm()
    recon_error = (fc2_weight.float() - W_shared).norm() / (fc2_norm + 1e-8)
    retained_energy = 1.0 - recon_error.item()
    logger.info(
        f"  fc2 weight reconstruction error: {recon_error:.4f} "
        f"(retained weight energy: {retained_energy:.4f})"
    )

    # 4. Fit the per-cluster residual experts on the tokens of each cluster.
    #
    # fc1 is shared by all experts (stored as shared_weight_1), so expert_weights_1
    # only holds zero sentinels.
    if expert_rank is None:
        expert_rank = max(1, shared_basis_rank // 2)
    expert_rank = min(expert_rank, fc2_weight.shape[0])
    W_residual_fc2 = fc2_weight.float() - W_shared  # (hidden, intermediate)
    bias_2 = fc2_bias.float() if fc2_bias is not None else torch.zeros(fc2_weight.shape[0])
    bias_1 = fc1_bias.float() if fc1_bias is not None else torch.zeros(intermediate_dim)
    act_fn = _detect_activation(ffn_module)
    w1_dev, b1_dev, res_dev = fc1_weight.float().to(device), bias_1.to(device), W_residual_fc2.to(device)
    with torch.no_grad():
        residual_out = torch.cat([
            (act_fn(nn.functional.linear(chunk.float().to(device), w1_dev, b1_dev)) @ res_dev.T).cpu()
            for chunk in activations.split(8192)
        ])
    fitted = fit_cluster_residuals(W_residual_fc2, bias_2, residual_out, all_labels, num_experts, expert_rank)

    expert_factors_2 = [(U_e, V_e) for U_e, V_e, _ in fitted]
    expert_weights_2 = [(U_e @ V_e).to(fc2_weight.dtype) for U_e, V_e in expert_factors_2]
    expert_biases_2 = [b_e.to(fc2_weight.dtype) for _, _, b_e in fitted]
    expert_weights_1 = [torch.zeros_like(fc1_weight) for _ in range(num_experts)]
    expert_biases_1 = [bias_1.clone() for _ in range(num_experts)]

    result = ExpertizedLayer(
        layer_name=layer_name,
        num_experts=num_experts,
        shared_basis_U=U_shared,
        shared_basis_S=S_shared,
        shared_basis_V=V_shared,
        shared_weight_1=fc1_weight.clone(),
        shared_bias_1=fc1_bias.clone() if fc1_bias is not None else None,
        expert_weights_1=expert_weights_1,
        expert_biases_1=expert_biases_1,
        expert_weights_2=expert_weights_2,
        expert_biases_2=expert_biases_2,
        cluster_labels=all_labels,
        cluster_centers=cluster_centers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        shared_rank=shared_basis_rank,
        reconstruction_error=recon_error.item(),
        expert_rank=expert_rank,
        expert_factors_2=expert_factors_2,
    )

    return result


def extract_all_experts(
    model: nn.Module,
    selected_layers: list,
    activations: Dict[str, torch.Tensor],
    num_experts: int = 4,
    shared_basis_rank: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    expert_rank: Optional[int] = None,
    random_grouping: bool = False,
    seed: int = 42,
) -> Dict[str, ExpertizedLayer]:
    """
    Extract experts for all selected layers.

    Args:
        model: Pretrained model
        selected_layers: List of LayerScore with selected=True
        activations: Dict of activations per layer
        num_experts: Number of experts per layer
        shared_basis_rank: SVD rank (None for auto)
        device: Torch device
        expert_rank: Rank of each residual expert (None = half the shared rank)
        random_grouping: Group tokens at random instead of by k-means (ablation D4)
        seed: Random seed of the k-means clustering

    Returns:
        Dict mapping layer name to ExpertizedLayer
    """
    results = {}

    from tqdm import tqdm
    for layer_score in tqdm(selected_layers, desc="Extracting experts"):
        if not layer_score.selected:
            continue

        name = layer_score.name
        if name not in activations:
            logger.warning(f"No activations for selected layer {name}, skipping")
            continue

        expertized = extract_experts(
            model=model,
            layer_name=name,
            activations=activations[name],
            num_experts=num_experts,
            shared_basis_rank=shared_basis_rank,
            device=device,
            expert_rank=expert_rank,
            random_grouping=random_grouping,
            seed=seed,
        )
        results[name] = expertized

    logger.info(f"Extracted experts for {len(results)} layers")
    return results


def build_moe_ffn(
    expertized: ExpertizedLayer,
    original_ffn: nn.Module,
    activation_fn: Optional[nn.Module] = None,
) -> nn.Module:
    """
    Build a MoE FFN from an ExpertizedLayer with an untrained placeholder router.

    Use build_moe_modules_from_expertized with fitted routers for inference.

    Args:
        expertized: ExpertizedLayer from extract_experts
        original_ffn: The original FFN module (for activation function)
        activation_fn: Override activation function (default: detect from original)
    """
    from clear_moe.moe_builder import assemble_moe_ffn
    from clear_moe.router import LinearRouter

    router = LinearRouter(expertized.hidden_dim, expertized.num_experts)
    return assemble_moe_ffn(expertized, router, activation_fn or _detect_activation(original_ffn))


def save_expertized_layers(
    expertized_layers: Dict[str, ExpertizedLayer],
    save_dir: str,
):
    """Save all expertized layers to disk."""
    from pathlib import Path

    save_path = Path(save_dir) / "expertized_layers"
    save_path.mkdir(parents=True, exist_ok=True)

    for name, exp in expertized_layers.items():
        clean_name = name.replace(".", "_")
        layer_path = save_path / f"{clean_name}.pt"

        state = {
            "layer_name": exp.layer_name,
            "num_experts": exp.num_experts,
            "shared_basis_U": exp.shared_basis_U,
            "shared_basis_S": exp.shared_basis_S,
            "shared_basis_V": exp.shared_basis_V,
            "shared_weight_1": exp.shared_weight_1,
            "shared_bias_1": exp.shared_bias_1,
            "expert_weights_1": exp.expert_weights_1,
            "expert_biases_1": exp.expert_biases_1,
            "expert_weights_2": exp.expert_weights_2,
            "expert_biases_2": exp.expert_biases_2,
            "cluster_labels": exp.cluster_labels,
            "cluster_centers": exp.cluster_centers,
            "hidden_dim": exp.hidden_dim,
            "intermediate_dim": exp.intermediate_dim,
            "shared_rank": exp.shared_rank,
            "reconstruction_error": exp.reconstruction_error,
            "expert_rank": exp.expert_rank,
            "expert_factors_2": exp.expert_factors_2,
        }
        torch.save(state, layer_path)
        logger.info(f"Saved expertized layer to {layer_path}")


def load_expertized_layers(load_dir: str) -> Dict[str, ExpertizedLayer]:
    """Load expertized layers from disk."""
    from pathlib import Path

    load_path = Path(load_dir) / "expertized_layers"
    results = {}

    for layer_file in sorted(load_path.glob("*.pt")):
        state = torch.load(layer_file, map_location="cpu", weights_only=False)
        exp = ExpertizedLayer(
            layer_name=state["layer_name"],
            num_experts=state["num_experts"],
            shared_basis_U=state["shared_basis_U"],
            shared_basis_S=state["shared_basis_S"],
            shared_basis_V=state["shared_basis_V"],
            shared_weight_1=state.get("shared_weight_1"),
            shared_bias_1=state.get("shared_bias_1"),
            expert_weights_1=state["expert_weights_1"],
            expert_biases_1=state["expert_biases_1"],
            expert_weights_2=state["expert_weights_2"],
            expert_biases_2=state["expert_biases_2"],
            cluster_labels=state["cluster_labels"],
            cluster_centers=state["cluster_centers"],
            hidden_dim=state["hidden_dim"],
            intermediate_dim=state["intermediate_dim"],
            shared_rank=state["shared_rank"],
            reconstruction_error=state["reconstruction_error"],
            expert_rank=state.get("expert_rank", 0),
            expert_factors_2=state.get("expert_factors_2"),
        )
        results[state["layer_name"]] = exp

    logger.info(f"Loaded {len(results)} expertized layers from {load_path}")
    return results


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

def _get_module(model: nn.Module, name: str) -> nn.Module:
    """Get a module by dot-separated name."""
    parts = name.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)
    return module


def _get_ffn_weights(
    ffn_module: nn.Module,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """
    Extract fc1 and fc2 weight matrices from an FFN module.

    Supports multiple FFN styles:
    - timm ViT: module.fc1.weight, module.fc2.weight
    - modules with exactly two linear layers, first fc1 and then fc2
    """
    if hasattr(ffn_module, "dwconv"):
        raise ValueError(
            "SegFormer Mix-FFNs have a depth-wise conv between fc1 and fc2, which a whole-FFN "
            "replacement would drop; use experiments/run_segmentation.py"
        )

    # Try timm-style
    if hasattr(ffn_module, "fc1") and hasattr(ffn_module, "fc2"):
        fc1_w = ffn_module.fc1.weight.data.cpu()
        fc1_b = ffn_module.fc1.bias.data.cpu() if ffn_module.fc1.bias is not None else None
        fc2_w = ffn_module.fc2.weight.data.cpu()
        fc2_b = ffn_module.fc2.bias.data.cpu() if ffn_module.fc2.bias is not None else None
        return fc1_w, fc1_b, fc2_w, fc2_b

    # Try finding any Linear children
    linears = [(n, m) for n, m in ffn_module.named_modules() if isinstance(m, nn.Linear)]
    if len(linears) == 2:
        fc1 = linears[0][1]
        fc2 = linears[-1][1]
        return (
            fc1.weight.data.cpu(),
            fc1.bias.data.cpu() if fc1.bias is not None else None,
            fc2.weight.data.cpu(),
            fc2.bias.data.cpu() if fc2.bias is not None else None,
        )

    raise ValueError(f"Cannot extract weights from FFN module: {type(ffn_module)}")


def _detect_activation(ffn_module: nn.Module) -> nn.Module:
    """Detect the activation function used in an FFN module."""
    for name, module in ffn_module.named_modules():
        if isinstance(module, nn.GELU):
            return nn.GELU()
        elif isinstance(module, nn.ReLU):
            return nn.ReLU()
        elif isinstance(module, nn.SiLU):
            return nn.SiLU()

    # Check for act_layer attribute (timm style)
    if hasattr(ffn_module, "act"):
        return type(ffn_module.act)()

    # Default to GELU (common in ViTs)
    return nn.GELU()
