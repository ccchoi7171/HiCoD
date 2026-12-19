"""CPU tiny LTX tests for Stage 2 utility learning."""

from __future__ import annotations

from dataclasses import replace

import torch
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.types import VIDEO_SCALE_FACTORS
from peft import LoraConfig, get_peft_model

from hicod.denoising import training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.utility import install_utilities
from models import ltx
from training.objective import joint_loss
from training.stage2.active import Example
from training.stage2.diagnostics import _agreement, contrast
from training.stage2.sampling import plan_case


def _tiny_backbone(blocks=1) -> LTXModel:
    model = LTXModel(
        model_type=LTXModelType.VideoOnly,
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=8,
        out_channels=8,
        num_layers=blocks,
        cross_attention_dim=64,
        apply_gated_attention=True,
        cross_attention_adaln=True,
        use_keyframes_abs_pos_embedding=True,
        double_precision_rope=True,
    )
    for name, parameter in model.named_parameters():
        if "scale_shift_table" in name or name == "keyframes_abs_pos_embedding":
            torch.nn.init.normal_(parameter, std=0.15)
    return model


def _model(*, seed: int = 6, beta: float = 1.0, dropout: float = 0.0, blocks: int = 1):
    torch.manual_seed(seed)
    model = ltx.LTXVideo(device="cpu", precision="fp32")
    model.scale_factors = VIDEO_SCALE_FACTORS
    base = _tiny_backbone(blocks)
    lora = model._strategy["lora"]
    model.transformer = get_peft_model(
        base,
        LoraConfig(r=32, lora_alpha=32, target_modules=lora["target_modules"], lora_dropout=dropout),
    )
    utilities = install_utilities(
        base,
        {
            "enabled": True,
            "blocks": list(range(blocks)),
            "grouping": "split",
            "width": 16,
            "measurement_probability": 0.5,
            "loss_weight": 1.0,
            "beta": beta,
            "target_scale": 1.0,
            "query_chunk": 128,
        },
    )
    model.requires_grad_(False)
    utilities.requires_grad_(True)
    model.train()
    return model, utilities


def _fixture(model, *, with_memory: bool = True):
    torch.manual_seed(3127)
    bank = ObservationMemoryBank(torch.randn(8, 5, 4, 4) * 0.02, 33, 24, (5, 6), (1, 1, 5, 5))
    gt = torch.randn(8, 5, 5, 6) * 0.02
    ids = (0, 4)
    memory = build_observation_memory(bank, 2, ids, ids, "cpu") if with_memory else None
    window, target = training_pair(
        model,
        bank,
        gt,
        ids,
        torch.tensor([0.5, 1.0]),
        torch.randn(1, 8, 2, 5, 6),
        memory=memory,
    )
    return window, target, torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)


def _predict(model, fixture, **kwargs):
    window, _, context, mask = fixture
    return predict_joint(model, window, context, mask, prompt_sigma=0.5, **kwargs)


def _parameters(utilities):
    return tuple(parameter for parameter in utilities.parameters() if parameter.requires_grad)


def _mse(prediction, target, valid):
    return ((prediction - target).square() * valid).sum() / valid.sum()


def _sign_score(prediction, target, valid):
    keep = valid & target.ne(0)
    return (prediction[keep].sign() == target[keep].sign()).float().mean()


def _ranking_score(prediction, target, valid):
    prediction, target = prediction[valid], target[valid]
    i, j = torch.triu_indices(target.numel(), target.numel(), offset=1)
    truth, estimate = target[i] - target[j], prediction[i] - prediction[j]
    keep = truth.ne(0)
    return torch.where(estimate[keep].eq(0), 0.5, (estimate[keep].sign() == truth[keep].sign()).float()).mean()


def test_zero_initialization_beta_zero_and_d0_match_native_without_mutation() -> None:
    model, utilities = _model(dropout=0.25)
    fixture = _fixture(model)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.05)
    window, _, context, _ = fixture
    tokens, text = window.tokens.clone(), context.clone()
    start = torch.get_rng_state()
    revised, aux = _predict(model, fixture, utility_mode="revision", return_aux=True)
    end = torch.get_rng_state()
    torch.set_rng_state(start)
    native = _predict(model, fixture, disable_utility=True)
    # Supplying an all-zero additive SDPA mask can select a numerically
    # different CPU kernel, while remaining within one FP32 ULP.
    torch.testing.assert_close(revised, native, rtol=0, atol=2.5e-7)
    assert torch.equal(end, torch.get_rng_state())
    assert torch.equal(window.tokens, tokens) and torch.equal(context, text)
    assert aux.bias.count_nonzero().item() == 0
    assert all(module.output.weight.count_nonzero().item() == 0 for module in utilities.values())

    beta_zero, beta_utilities = _model(beta=0.0)
    beta_fixture = _fixture(beta_zero)
    with torch.no_grad():
        for module in beta_utilities.values():
            module.output.weight.normal_()
    assert torch.equal(
        _predict(beta_zero, beta_fixture, utility_mode="revision"),
        _predict(beta_zero, beta_fixture, disable_utility=True),
    )
    d0_model, d0_utilities = _model()
    with torch.no_grad():
        for module in d0_utilities.values():
            module.output.weight.normal_()
    d0 = _fixture(d0_model, with_memory=False)
    assert torch.equal(_predict(d0_model, d0), _predict(d0_model, d0, disable_utility=True))
    print({"zero_init_native_max_error": (revised - native).abs().max().item()})


def test_predictor_uses_permitted_memory_but_not_forbidden_memory() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.05)
    _, baseline = _predict(model, fixture, utility_mode="revision", return_aux=True)
    _, no_summary = _predict(model, fixture, utility_mode="revision", utility_summary="zero", return_aux=True)
    window = fixture[0]
    assert window.memory is not None

    def changed(frame: int):
        start, stop = window.memory.frame_token_ranges[frame]
        tokens = window.tokens.clone()
        tokens[:, window.active_count + start : window.active_count + stop].add_(3.0)
        return (replace(window, tokens=tokens), *fixture[1:])

    _, permitted = _predict(model, changed(1), utility_mode="revision", return_aux=True)
    _, forbidden = _predict(model, changed(3), utility_mode="revision", return_aux=True)
    first = slice(0, 30)
    valid = baseline.valid[:, :, first]
    assert torch.equal(baseline.valid, permitted.valid) and torch.equal(baseline.valid, forbidden.valid)
    assert not torch.equal(baseline.u[baseline.valid], no_summary.u[baseline.valid])
    assert not torch.equal(baseline.u[:, :, first][valid], permitted.u[:, :, first][valid])
    assert torch.equal(baseline.u[:, :, first][valid], forbidden.u[:, :, first][valid])


def test_checkpointing_preserves_revision_output_loss_and_utility_gradient() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.02)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    results = []
    for enabled in (False, True):
        model.load_state_dict(state)
        model.transformer.get_base_model().set_gradient_checkpointing(enabled)
        model.zero_grad(set_to_none=True)
        velocity, _ = _predict(model, fixture, utility_mode="revision", return_aux=True)
        loss = joint_loss(fixture[0], velocity, fixture[1])
        loss.backward()
        results.append(
            (velocity.detach(), loss.detach(), tuple(p.grad.detach().clone() for p in _parameters(utilities)))
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    for actual, expected in zip(results[0][2], results[1][2], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    print(
        {
            "checkpoint_output_max_error": (results[0][0] - results[1][0]).abs().max().item(),
            "checkpoint_loss_error": (results[0][1] - results[1][1]).abs().item(),
            "checkpoint_grad_max_error": max(
                (a - b).abs().max().item() for a, b in zip(results[0][2], results[1][2], strict=True)
            ),
        }
    )


def test_measurement_learns_leaf_bias_target_then_revision_updates_from_fm_only() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    window, target, _, _ = fixture
    _, initial = _predict(model, fixture, utility_mode="measurement", return_aux=True)
    leaf = torch.zeros_like(initial.u, requires_grad=True)
    measured = _predict(model, fixture, utility_override=leaf)
    actual_target = -torch.autograd.grad(joint_loss(window, measured, target), leaf)[0].detach()
    valid = initial.valid
    initial_mse = _mse(initial.u.detach(), actual_target, valid)
    initial_sign = _sign_score(initial.u.detach(), actual_target, valid)
    initial_rank = _ranking_score(initial.u.detach(), actual_target, valid)
    frozen = {name: p.detach().clone() for name, p in model.named_parameters() if "hicod_utilities" not in name}
    optimizer = torch.optim.Adam(_parameters(utilities), lr=1e-4)
    output_gradient = hidden_gradient = None
    for step in range(100):
        optimizer.zero_grad(set_to_none=True)
        velocity, aux = _predict(model, fixture, utility_mode="measurement", return_aux=True)
        (joint_loss(window, velocity, target) + aux.weighted_u2).backward()
        if step == 0:
            output_gradient = sum(m.output.weight.grad.detach().square().sum() for m in utilities.values()).sqrt()
        if step == 1:
            hidden_gradient = sum(
                p.grad.detach().square().sum()
                for module in utilities.values()
                for name, p in module.named_parameters()
                if not name.startswith("output.") and p.grad is not None
            ).sqrt()
        optimizer.step()

    _, learned = _predict(model, fixture, utility_mode="measurement", return_aux=True)
    final_mse = _mse(learned.u.detach(), actual_target, valid)
    final_sign = _sign_score(learned.u.detach(), actual_target, valid)
    final_rank = _ranking_score(learned.u.detach(), actual_target, valid)
    assert output_gradient is not None and output_gradient.item() > 0
    assert hidden_gradient is not None and hidden_gradient.item() > 0
    assert final_mse < initial_mse and final_sign > initial_sign and final_rank > initial_rank
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert torch.equal(parameter, frozen[name]), name
            assert parameter.grad is None

    optimizer.zero_grad(set_to_none=True)
    revision, _ = _predict(model, fixture, utility_mode="revision", return_aux=True)
    joint_loss(window, revision, target).backward()
    revision_gradient = sum(p.grad.detach().square().sum() for p in _parameters(utilities)).sqrt()
    before = tuple(p.detach().clone() for p in _parameters(utilities))
    optimizer.step()
    assert revision_gradient.item() > 0
    assert any(not torch.equal(old, new) for old, new in zip(before, _parameters(utilities), strict=True))
    print(
        {
            "leaf_target_abs_mean": actual_target[valid].abs().mean().item(),
            "utility_mse": [initial_mse.item(), final_mse.item()],
            "sign_score": [initial_sign.item(), final_sign.item()],
            "ranking_score": [initial_rank.item(), final_rank.item()],
            "first_output_grad": output_gradient.item(),
            "hidden_grad_after_one_update": hidden_gradient.item(),
            "revision_fm_grad": revision_gradient.item(),
        }
    )


def test_multiblock_checkpoint_surrogate_matches_leaf_loss_for_shared_lora():
    model, utilities = _model(blocks=2)
    model.transformer.get_base_model().set_gradient_checkpointing(True)
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.requires_grad_(True)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.01)
    fixture = _fixture(model)
    window, target = fixture[:2]
    with torch.no_grad():
        _, init = _predict(model, fixture, return_aux=True)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    leaf = torch.zeros_like(init.bias, requires_grad=True)
    velocity, reference = _predict(model, fixture, return_aux=True, utility_override=leaf)
    fm = joint_loss(window, velocity, target)
    (g,) = torch.autograd.grad(fm, leaf, retain_graph=True)
    assert all(x.abs().sum() > 0 for x in g)
    explicit = fm + (reference.u + g.detach())[reference.valid].square().mean()
    expected = torch.autograd.grad(explicit, params)
    measured, aux = _predict(model, fixture, return_aux=True, utility_mode="measurement")
    actual = torch.autograd.grad(joint_loss(window, measured, target) + aux.weighted_u2, params)
    torch.testing.assert_close(measured, velocity, atol=0, rtol=0)
    assert len(aux.blocks) == 2 and aux.bias.eq(0).all()
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-5)
    print({"multiblock_shared_max": max(float((a - b).abs().max()) for a, b in zip(expected, actual, strict=True))})


def test_one_factor_diagnostics_with_nonzero_predictor():
    model, utilities = _model()
    model.requires_grad_(False).eval()
    utilities["0"].output.weight.normal_(std=0.1)
    cfg: dict = {
        "hierarchical": {"prompt_sigma": 0.5},
        "utility": {"target_scale": 1.0},
        "validation": {"delta": 0.05, "probes": 4},
    }
    for step in (8, 9):
        plan = plan_case(5, step, max_active=2, window_size=2, window_overlap=0, k=2)
        assert plan.depth == 1 and plan.ids == (0, 2)
        torch.manual_seed(123)
        bank = ObservationMemoryBank(torch.randn(8, 5, 4, 4), 33, 24, (5, 6), (1, 1, 5, 5))
        memory = build_observation_memory(bank, plan.depth, plan.global_ids, plan.ids, "cpu")
        window, target = training_pair(
            model,
            bank,
            torch.randn(8, 5, 5, 6),
            plan.ids,
            torch.tensor(plan.sigmas),
            torch.randn(1, 8, 2, 5, 6),
            memory=memory,
        )
        context, mask = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        ex = Example(window, target, context, mask, plan, {})
        frozen = window.tokens.clone()
        rng = torch.get_rng_state()
        velocity, aux = _predict(model, (window, target, context, mask), return_aux=True, profile=True)
        results = {}
        for mode in ("zero", "shuffle", "summary", "gradient", "perturb", "new_observed", "new_generated"):
            cfg["validation"]["contrast"] = mode
            result = contrast(model, ex, velocity, aux, None, cfg)
            assert "skipped" not in result
            results[mode] = result
        assert results["shuffle"]["velocity_delta_mse"] > 0
        assert results["summary"]["summary_u_delta"]["abs_quantiles"][-1] > 0
        print({"zero_grad_kernel_diff": results["zero"]["control_fm"] - results["gradient"]["control_fm"]})
        assert abs(results["zero"]["control_fm"] - results["gradient"]["control_fm"]) < 1e-6
        assert results["perturb"]["zero_forward_fm"] == results["zero"]["control_fm"]
        assert results["gradient"]["zero_mse"] > 0
        assert results["perturb"]["directional"]["count"] == 8
        for mode in ("new_observed", "new_generated"):
            assert results[mode]["existing_control_fm"] != results[mode]["existing_fm"]
        assert torch.equal(window.tokens, frozen) and torch.equal(rng, torch.get_rng_state())
        assert all(p.grad is None for p in model.parameters())
        print({"diagnostic_step": step, "normal_fm": joint_loss(window, velocity, target).item(), "results": results})


def test_tied_rank_and_zero_controls():
    x = torch.tensor([1.0, 1.0, 3.0, 4.0, 0.0])
    y = torch.tensor([1.0, 2.0, 3.0, 3.0, 5.0])
    result = _agreement(x, y)
    # Average ranks [1.5,1.5,3,4] and [1,2,3.5,3.5].
    assert result["usable"] == 4 and result["near_zero"] == 1
    assert abs(result["spearman"] - 8 / 9) < 1e-12
    assert _agreement(x, torch.zeros_like(x))["sign_match"] is None


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items() if name.startswith("test_") and callable(value))
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} passed")
