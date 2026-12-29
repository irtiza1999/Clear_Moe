"""Tests for clear_moe/skip_experts.py (CPU, no downloads)."""
import pytest
import torch
import torch.nn as nn

from clear_moe.skip_experts import SkipExpertFFN, fit_skip_experts


class Ffn(nn.Module):
    def __init__(self, d=16, h=64):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(d, h), nn.GELU(), nn.Linear(h, d)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    ffn = Ffn().eval()
    centres = 3 * torch.randn(4, 16)
    return ffn, centres[torch.randint(4, (4000,))] + 0.5 * torch.randn(4000, 16)


def rel_error(module, ffn, x):
    with torch.no_grad():
        y = ffn(x)
        return ((module(x) - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum()).item()


@pytest.mark.parametrize("experts,dispatch", [(1, "grouped"), (4, "grouped"), (4, "capacity"), (4, "batched")])
def test_all_neurons_reproduce_dense(setup, experts, dispatch):
    ffn, x = setup
    assert rel_error(fit_skip_experts(ffn, x, experts, keep=1.0, dispatch=dispatch)[0], ffn, x) < 1e-6


def test_routed_experts_beat_static_pruning_on_clustered_tokens(setup):
    ffn, x = setup
    static = rel_error(fit_skip_experts(ffn, x, 1, keep=0.125)[0], ffn, x)
    assert rel_error(fit_skip_experts(ffn, x, 4, keep=0.125)[0], ffn, x) < 0.8 * static


def test_reported_error_is_the_error_of_the_module(setup):
    ffn, x = setup
    for experts in (1, 4):
        module, info = fit_skip_experts(ffn, x, experts, keep=0.25)
        assert rel_error(module, ffn, x) == pytest.approx(info["error"], rel=1e-3)


def test_grouped_dispatch_matches_per_token_loop(setup):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25)
    x = x[:60].reshape(3, 20, 16)
    label = module.scores(x).argmax(-1)
    loop = torch.stack([torch.stack([module.expert(label[i, j], x[i, j]) for j in range(20)]) for i in range(3)])
    assert torch.allclose(module(x), loop, atol=1e-5)


def test_grouped_dispatch_does_not_depend_on_the_batch(setup):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25)
    assert torch.allclose(module(x[:50]), module(x)[:50], atol=1e-5)


@pytest.mark.parametrize("n", [4, 101, 400])
def test_capacity_dispatch_uses_every_token_once_in_equal_groups(setup, n):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25, dispatch="capacity")
    order = module._equal_groups(module.scores(x[:n]))
    assert order.sort().values.tolist() == list(range(n))
    label = torch.empty(n, dtype=torch.long)
    label[order] = (torch.arange(n) // (n // 4)).clamp_max(3)
    loop = torch.stack([module.expert(label[i], x[i]) for i in range(n)])
    assert torch.allclose(module(x[:n]), loop, atol=1e-5)


@pytest.mark.parametrize("n", [4, 101, 400])
def test_batched_dispatch_matches_loop_over_equal_blocks(setup, n):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25, dispatch="batched")
    order = module.scores(x[:n]).argmax(1).argsort()
    label = torch.empty(n, dtype=torch.long)
    label[order] = torch.arange(n) // -(-n // 4)
    loop = torch.stack([module.expert(label[i], x[i]) for i in range(n)])
    assert torch.allclose(module(x[:n]), loop, atol=1e-5)


def test_batched_router_is_balanced(setup):
    ffn, x = setup
    _, info = fit_skip_experts(ffn, x, 4, keep=0.25, dispatch="batched")
    assert max(info["load"]) < 0.3 and min(info["load"]) > 0.2


def test_expert_that_gets_no_token(setup):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25)
    module.router_b[2] = -1e6
    assert torch.isfinite(module(x[:20])).all() and (module.scores(x[:20]).argmax(1) != 2).all()


def test_weights_shrink_with_the_neurons_kept(setup):
    ffn, x = setup
    module, _ = fit_skip_experts(ffn, x, 4, keep=0.25)
    assert isinstance(module, SkipExpertFFN) and module.w1.shape == (4, 16, 16) and module.w2.shape == (4, 16, 16)
