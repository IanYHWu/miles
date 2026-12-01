"""A full fine-tuning window reduces its gradients once, steps under the request's AdamParams, and never steps on a
non-finite gradient."""

import math
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.full_finetune import model as full_model
from miles.backends.megatron_utils.full_finetune.model import GradientWindow

ADAM = {
    "learning_rate": 1e-6,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.1,
    "grad_clip_norm": 1.0,
}


class _FakeChild:
    def __init__(self, params: list[torch.nn.Parameter] | None = None) -> None:
        self.config = SimpleNamespace(clip_grad=0.0)
        self.is_stub_optimizer = False
        self._params = params if params is not None else []

    def get_parameters(self) -> list[torch.nn.Parameter]:
        return self._params


class _FakeOptimizer:
    """Duck ChainedOptimizer: records the step choreography without a Megatron build."""

    def __init__(
        self,
        *,
        grad_norm: float = 2.0,
        found_inf: bool = False,
        group_norms: dict[str, float] | None = None,
        params: list[torch.nn.Parameter] | None = None,
    ) -> None:
        self.chained_optimizers = [_FakeChild(params), _FakeChild()]
        self.param_groups = [
            {"lr": torch.tensor(0.0), "wd_mult": 1.0},
            {"lr": 0.0, "wd_mult": 0.0},
        ]
        self._grad_norm = grad_norm
        self._found_inf = found_inf
        self._group_norms = group_norms or {}
        self.calls: list[str] = []

    def prepare_grads(self) -> bool:
        self.calls.append("prepare_grads")
        return self._found_inf

    def get_grad_norm(self) -> float:
        self.calls.append("get_grad_norm")
        return self._grad_norm

    def _compute_grad_norms_by_group(self) -> dict[str, float]:
        self.calls.append("group_norms")
        return dict(self._group_norms)

    def step_with_ready_grads(self) -> bool:
        self.calls.append("step_with_ready_grads")
        return True

    def zero_grad(self) -> None:
        self.calls.append("zero_grad")


class _FakeChunk:
    def __init__(self) -> None:
        self.zeroed = 0

    def zero_grad_buffer(self) -> None:
        self.zeroed += 1


@pytest.fixture
def reductions(monkeypatch):
    calls = []
    monkeypatch.setattr(full_model, "finalize_model_grads_with_empty_cache", lambda *args: calls.append(args))
    monkeypatch.setattr(full_model.ModelCompanionWeightVersionUtils, "bump_weight_version", lambda model: None)
    return calls


def test_a_window_reduces_its_gradients_once_at_the_step(reductions):
    model, optimizer, window = [_FakeChunk()], _FakeOptimizer(), GradientWindow()
    window.defer_reduction(model, None)
    window.defer_reduction(model, None)

    full_model.optim_step(model, optimizer, window, ADAM)
    assert reductions == [(model, None)]

    full_model.optim_step(model, optimizer, window, ADAM)
    assert len(reductions) == 1, "a step with no backward since the last has nothing to reduce"


def test_adam_params_reach_every_group_with_megatrons_weight_decay_multiplier(reductions):
    optimizer = _FakeOptimizer()

    full_model.optim_step([_FakeChunk()], optimizer, GradientWindow(), ADAM)

    decayed, undecayed = optimizer.param_groups
    assert decayed["lr"].item() == pytest.approx(1e-6) and decayed["weight_decay"] == pytest.approx(0.1)
    assert undecayed["lr"] == pytest.approx(1e-6) and undecayed["weight_decay"] == 0.0
    assert all(group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8 for group in optimizer.param_groups)
    assert [child.config.clip_grad for child in optimizer.chained_optimizers] == [1.0, 1.0]


def test_a_finite_step_reports_its_norm_and_drops_the_window(reductions, monkeypatch):
    clipped = []
    monkeypatch.setattr(
        full_model,
        "clip_grad_by_total_norm_fp32",
        lambda params, max_norm, total_norm: clipped.append((len(params), max_norm, total_norm)),
    )
    param = torch.nn.Parameter(torch.ones(2))
    model, optimizer = [_FakeChunk()], _FakeOptimizer(grad_norm=2.0, params=[param])

    outcome = full_model.optim_step(model, optimizer, GradientWindow(), ADAM)

    assert outcome == {"grad_norm": 2.0}
    assert optimizer.calls == ["prepare_grads", "get_grad_norm", "group_norms", "step_with_ready_grads", "zero_grad"]
    assert clipped == [(1, 1.0, 2.0)]
    assert model[0].zeroed == 1


def test_zero_grad_clip_norm_skips_clipping_and_still_reports_grad_norm(reductions, monkeypatch):
    clipped = []
    monkeypatch.setattr(full_model, "clip_grad_by_total_norm_fp32", lambda *args, **kwargs: clipped.append(args))
    param = torch.nn.Parameter(torch.ones(2))
    optimizer = _FakeOptimizer(grad_norm=3.5, params=[param])

    outcome = full_model.optim_step([_FakeChunk()], optimizer, GradientWindow(), {**ADAM, "grad_clip_norm": 0.0})

    assert outcome == {"grad_norm": 3.5}
    assert clipped == []


def test_separate_grad_norm_groups_clip_independently(reductions, monkeypatch):
    clipped = []
    monkeypatch.setattr(
        full_model,
        "clip_grad_by_total_norm_fp32",
        lambda params, max_norm, total_norm: clipped.append((params, max_norm, total_norm)),
    )
    main_param = torch.nn.Parameter(torch.ones(2))
    mtp_param = torch.nn.Parameter(torch.ones(2))
    mtp_param.grad_norm_group = "mtp"
    optimizer = _FakeOptimizer(grad_norm=2.0, group_norms={"mtp": 4.0}, params=[main_param, mtp_param])

    outcome = full_model.optim_step([_FakeChunk()], optimizer, GradientWindow(), ADAM)

    assert outcome == {"grad_norm": 2.0}
    assert clipped == [([main_param], 1.0, 2.0), ([mtp_param], 1.0, 4.0)]


@pytest.mark.parametrize(
    "optimizer,short_circuits",
    [
        (_FakeOptimizer(grad_norm=math.nan), False),
        (_FakeOptimizer(grad_norm=math.inf), False),
        (_FakeOptimizer(found_inf=True), True),
        (_FakeOptimizer(grad_norm=1.0, group_norms={"mtp": math.nan}), False),
    ],
    ids=["nan-norm", "inf-norm", "found-inf", "nan-group-norm"],
)
def test_a_non_finite_gradient_never_reaches_the_weights(reductions, optimizer, short_circuits):
    model, window = [_FakeChunk()], GradientWindow()
    window.defer_reduction(model, None)

    outcome = full_model.optim_step(model, optimizer, window, ADAM)

    assert outcome == {"skipped_nonfinite": 1.0}
    assert "step_with_ready_grads" not in optimizer.calls
    if short_circuits:
        assert optimizer.calls == ["prepare_grads", "zero_grad"]
    assert optimizer.calls[-1] == "zero_grad" and model[0].zeroed == 1
    assert not window.reduction_pending
