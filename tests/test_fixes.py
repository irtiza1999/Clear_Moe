"""
Regression tests for the extraction pipeline. They run on CPU with random weights: no downloads.

  pytest tests -q
"""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

from clear_moe.baselines import balanced_neuron_groups, extract_disjoint_experts, extract_global_residual, extract_svd_only
from clear_moe.extraction import build_moe_ffn, extract_experts, load_expertized_layers, save_expertized_layers
from clear_moe.metrics import count_active_params
from clear_moe.models import get_model_input_transform
from clear_moe.moe_builder import ClearMoEFFN, assemble_moe_ffn
from clear_moe.router import AdaptiveRouter, LinearRouter, RandomRouter
from clear_moe.scoring import compute_multimodality

D, H, E = 32, 128, 4


class Ffn(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(D, H), nn.GELU(), nn.Linear(H, D)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Ffn()


class FixedRouter(nn.Module):
    """Returns preset (indices, weights)."""

    def __init__(self, idx, weights=None):
        super().__init__()
        self.idx, self.weights = idx, torch.ones(idx.shape) if weights is None else weights

    def forward(self, x):
        return self.idx, self.weights, None


@pytest.fixture
def setup():
    torch.manual_seed(0)
    np.random.seed(0)
    model = Model().eval()
    nn.init.normal_(model.mlp.fc2.bias)  # a bias large enough that dropping it is visible
    centers = 3 * torch.randn(E, D)
    x = centers[torch.arange(2000) % E] + torch.randn(2000, D)
    return model, x


def weights(ffn):
    return ffn.fc1.weight.data, ffn.fc1.bias.data, ffn.fc2.weight.data, ffn.fc2.bias.data


def error(module, model, x):
    with torch.no_grad():
        return (module(x) - model.mlp(x)).pow(2).mean().item()


# 1. Experts are really different, and are fitted to their own cluster
def test_experts_are_not_scalar_copies(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    a, b = exp.expert_weights_2[0].flatten(), exp.expert_weights_2[1].flatten()
    assert torch.cosine_similarity(a, b, dim=0).abs() < 0.99


def test_right_expert_beats_wrong_expert_and_basis_alone(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    labels = torch.from_numpy(exp.cluster_labels).long()
    right = error(assemble_moe_ffn(exp, FixedRouter(labels), nn.GELU()), model, x)
    wrong = error(assemble_moe_ffn(exp, FixedRouter((labels + 1) % E), nn.GELU()), model, x)
    w1, b1, w2, b2 = weights(model.mlp)
    basis = error(extract_svd_only(w1, b1, w2, 8, nn.GELU(), b2), model, x)
    assert right < 0.5 * wrong
    assert right < 0.5 * basis


@pytest.mark.parametrize("shared,expert", [(D, 1), (8, D)])
def test_full_rank_reproduces_dense(setup, shared, expert):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=shared, expert_rank=expert)
    assert error(assemble_moe_ffn(exp, RandomRouter(E), nn.GELU()), model, x) < 1e-9


def test_moe_ffn_uses_no_more_arithmetic_than_dense(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E)  # default ranks
    macs = {}
    for name, module in (("dense", model.mlp), ("moe", build_moe_ffn(exp, model.mlp))):
        total, hooks = [], []
        for m in module.modules():
            if isinstance(m, nn.Linear):
                hooks.append(m.register_forward_hook(lambda m, i, o: total.append(len(i[0]) * m.weight.numel())))
        with torch.no_grad():
            module(x)
        [h.remove() for h in hooks]
        macs[name] = sum(total)
    assert macs["moe"] <= macs["dense"]


def test_empty_cluster_still_gets_a_usable_expert(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x[:1].repeat(50, 1), E, shared_basis_rank=8, expert_rank=D)
    assert all(w.abs().sum() > 0 for w in exp.expert_weights_2)


# 2, 4. Baselines keep the fc2 bias
def test_global_residual_and_full_rank_svd_equal_dense(setup):
    model, x = setup
    w1, b1, w2, b2 = weights(model.mlp)
    assert error(extract_global_residual(w1, b1, w2, 8, nn.GELU(), b2), model, x) < 1e-9
    assert error(extract_svd_only(w1, b1, w2, D, nn.GELU(), b2), model, x) < 1e-9


# 3. Disjoint experts are routed and balanced
def test_disjoint_experts_need_a_router(setup):
    model, x = setup
    module, _ = extract_disjoint_experts(*weights(model.mlp), x, E, nn.GELU())
    with pytest.raises(RuntimeError, match="router"):
        module(x)


@pytest.mark.parametrize("random_grouping", [True, False])
def test_disjoint_experts_partition_the_neurons(setup, random_grouping):
    model, x = setup
    module, labels = extract_disjoint_experts(*weights(model.mlp), x, E, nn.GELU(), random_grouping=random_grouping)
    assert [f.out_features for f in module.expert_fc1s] == [H // E] * E
    with torch.no_grad():  # all groups together are the dense layer (its bias is counted E times)
        total = sum(f2(module.act(f1(x))) for f1, f2 in zip(module.expert_fc1s, module.expert_fc2s))
        assert torch.allclose(total - (E - 1) * model.mlp.fc2.bias, model.mlp(x), atol=1e-4)
    module.router = FixedRouter(torch.from_numpy(labels))
    good = error(module, model, x)
    module.router = FixedRouter(torch.from_numpy((labels + 1) % E))
    assert good < error(module, model, x)


def test_balanced_groups_on_degenerate_weights():
    w = torch.randn(1, D).repeat(H, 1) + 1e-3 * torch.randn(H, D)
    w[0] *= -50  # an outlier that plain k-means would isolate
    assert np.bincount(balanced_neuron_groups(w, E, 0)).tolist() == [H // E] * E


# 5. Preprocessing comes from the checkpoint
@pytest.mark.parametrize("name,mean", [("vit_small_patch16_224", 0.5), ("deit_small_patch16_224", 0.485)])
def test_transform_uses_checkpoint_normalisation(name, mean):
    tf = get_model_input_transform({"model": {"source": "timm", "name": name}})
    normalise = next(t for t in tf.transforms if type(t).__name__ == "Normalize")
    assert float(normalise.mean[0]) == pytest.approx(mean)
    assert tf.transforms[0].size in (248, (248, 248))  # crop 0.9 of 224


# 6. Silhouette is reported as is
def test_multimodality_is_a_plain_silhouette():
    np.random.seed(0)
    assert compute_multimodality(torch.randn(2000, 64)) < 0.1
    blobs = 50 * torch.randn(4, 64)[torch.arange(2000) % 4] + torch.randn(2000, 64)
    assert compute_multimodality(blobs) > 0.8


# 7. A second expert is used exactly where the router asks for it
def test_top2_routing_adds_the_weighted_second_expert(setup):
    model, x = setup
    x = x[:3]
    exp = extract_experts(model, "mlp", setup[1], E, shared_basis_rank=8, expert_rank=4)
    idx = torch.tensor([[0, 1], [2, 3], [1, 0]])
    w = torch.tensor([[1.0, 0.0], [0.6, 0.4], [0.5, 0.5]])
    moe = assemble_moe_ffn(exp, FixedRouter(idx, w), nn.GELU())
    with torch.no_grad():
        z = moe.activation(moe.shared_fc1(x))
        expected = moe.shared_fc2(z)
        for t in range(3):
            for k in range(2):
                expected[t] += w[t, k] * moe.expert_fc2s[idx[t, k]](z[t])
        assert torch.allclose(moe(x), expected, atol=1e-5)


def test_adaptive_router_differs_from_top1(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    adaptive, linear = AdaptiveRouter(D, E, confidence_threshold=0.99), LinearRouter(D, E)
    linear.gate.load_state_dict(adaptive.gate.state_dict())
    with torch.no_grad():
        a, b = (assemble_moe_ffn(exp, r, nn.GELU())(x) for r in (adaptive, linear))
    assert not torch.allclose(a, b, atol=1e-3)


def test_grouped_dispatch_matches_per_token_loop(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    idx = torch.randint(0, 2, (2, 50))  # two experts stay empty; input keeps its (B, T, D) shape
    moe = assemble_moe_ffn(exp, FixedRouter(idx.flatten()), nn.GELU())
    with torch.no_grad():
        out = moe(x[:100].reshape(2, 50, D))
        z = moe.activation(moe.shared_fc1(x[:100]))
        ref = torch.stack([moe.shared_fc2(z[t]) + moe.expert_fc2s[idx.flatten()[t]](z[t]) for t in range(100)])
    assert out.shape == (2, 50, D)
    assert torch.allclose(out.reshape(-1, D), ref, atol=1e-5)


# 8. Active parameters include one expert and the router
def test_active_params_count_one_expert_and_router(setup):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    moe = build_moe_ffn(exp, model.mlp)
    size = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    r = count_active_params(moe)
    assert r["total_params"] == size(moe)
    assert r["active_params"] == size(moe) - (E - 1) * size(moe.expert_fc2s[0])
    assert r["active_params"] > size(moe.shared_fc1) + size(moe.shared_fc2) + size(moe.router)
    assert count_active_params(model)["param_reduction_pct"] == 0


def test_save_load_roundtrip(setup, tmp_path):
    model, x = setup
    exp = extract_experts(model, "mlp", x, E, shared_basis_rank=8, expert_rank=4)
    save_expertized_layers({"mlp": exp}, str(tmp_path))
    loaded = load_expertized_layers(str(tmp_path))["mlp"]
    router = FixedRouter(torch.from_numpy(exp.cluster_labels).long())
    with torch.no_grad():
        assert torch.equal(assemble_moe_ffn(exp, router, nn.GELU())(x), assemble_moe_ffn(loaded, router, nn.GELU())(x))


# Segmentation: layers are really converted
def test_segformer_layers_are_replaced():
    transformers = pytest.importorskip("transformers")
    from experiments.run_segmentation import ClearMoELinear, extract_moe_for_segformer
    torch.manual_seed(0)
    model = transformers.SegformerForSemanticSegmentation(transformers.SegformerConfig(num_labels=5)).eval()
    loader = [(torch.randn(1, 3, 64, 64), None) for _ in range(2)]
    moe, names = extract_moe_for_segformer(copy.deepcopy(model), loader, torch.device("cpu"), num_layers=3)
    assert len(names) == 3
    assert all(isinstance(moe.get_submodule(n), ClearMoELinear) for n in names)
    with torch.no_grad():
        a, b = model(loader[0][0]).logits, moe(loader[0][0]).logits
    assert a.shape == b.shape and not torch.equal(a, b)


def test_segmentation_refuses_unknown_models():
    pytest.importorskip("transformers")
    from experiments.run_segmentation import get_segformer_ffn_layers
    with pytest.raises(RuntimeError, match="No SegFormer"):
        get_segformer_ffn_layers(Model())


# Other code paths
def test_seed_changes_the_clustering(setup):
    model, _ = setup
    x = torch.randn(2000, D)
    a, b, c = (extract_experts(model, "mlp", x, E, shared_basis_rank=8, seed=s).cluster_labels for s in (0, 1, 0))
    assert (a == c).all() and not (a == b).all()


def test_huggingface_vit_layers_use_the_real_fc2():
    transformers = pytest.importorskip("transformers")
    from clear_moe.extraction import _get_ffn_weights
    from clear_moe.models import _get_hf_vit_ffn_layers
    model = transformers.ViTModel(transformers.ViTConfig(num_hidden_layers=2, hidden_size=24, num_attention_heads=2, intermediate_size=48))
    layers = _get_hf_vit_ffn_layers(model)
    assert len(layers) == 2
    w1, _, w2, _ = _get_ffn_weights(layers[0].module)
    assert w1.shape == (48, 24) and w2.shape == (24, 48)


def test_whole_ffn_extraction_refuses_segformer_blocks():
    transformers = pytest.importorskip("transformers")
    from clear_moe.extraction import _get_ffn_weights
    model = transformers.SegformerModel(transformers.SegformerConfig())
    mixffn = next(m for m in model.modules() if type(getattr(m, "dwconv", None)).__name__ == "SegformerDepthWiseConv")
    with pytest.raises(ValueError, match="depth-wise"):
        _get_ffn_weights(mixffn)
