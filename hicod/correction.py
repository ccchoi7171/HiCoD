"""Observation-guided hidden correction for selected video self-attention blocks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ltx_core.model.transformer.rope import apply_rotary_emb
from torch import Tensor, nn

if TYPE_CHECKING:
    from hicod.attention import JointAttention


@dataclass(frozen=True)
class CorrectionDiagnostics:
    correction: Tensor
    gate_mean: Tensor
    gate_min: Tensor
    gate_max: Tensor
    correction_norm: Tensor
    hidden_norm: Tensor
    valid_queries: Tensor
    lookup_elements: Tensor
    gate_histogram: Tensor


@dataclass
class CorrectionRuntime:
    """Per-block state consumed immediately by its checkpoint closure."""

    corrector: MemoryCorrector
    score_pairs: Tensor | None
    score_relations: Tensor | None
    capture: tuple[Tensor, ...] | None = None
    profile: bool = False
    collect: bool = True
    timings: dict[str, float] | None = None


class MemoryCorrector(nn.Module):
    """Low-rank residual from allowed observation values into active hidden states."""

    def __init__(self, hidden_dim: int, rank: int, gate_bias: float = -2.0) -> None:
        super().__init__()
        if hidden_dim < 1 or rank < 1 or rank > hidden_dim:
            raise ValueError("Correction rank must be in [1, hidden_dim]")
        self.down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        self.gate = nn.Linear(2, 1, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)

    def forward(
        self, hidden: Tensor, q: Tensor, k: Tensor, v: Tensor, plan: JointAttention, heads: int
    ) -> tuple[Tensor, CorrectionDiagnostics | None]:
        """Correct generated Active rows using only their explicitly allowed Memory."""
        n, total = plan.active_count, plan.valid_count
        if hidden.shape != q.shape or q.shape != k.shape or k.shape != v.shape:
            raise ValueError("Correction expects aligned hidden and QKV tensors")
        if hidden.shape[1] < total or hidden.shape[-1] % heads:
            raise ValueError("Correction tensors do not match the joint attention plan")
        if plan.generation_mask is None or plan.active_sigmas is None:
            raise ValueError("Correction requires inference-available generation mask and sigmas")
        if plan.generation_mask.shape != (hidden.shape[0], n) or plan.active_sigmas.shape != (n,):
            raise ValueError("Correction mask or sigmas do not match Active tokens")

        width = hidden.shape[-1] // heads
        qa = _split(apply_rotary_emb(q[:, :total], plan.actual_pe, plan.rope_type), heads)
        ka = _split(apply_rotary_emb(k[:, :total], plan.actual_pe, plan.rope_type), heads)
        values = _split(v[:, :total], heads)
        expected = torch.zeros_like(v[:, :n])
        valid = torch.zeros((hidden.shape[0], n), dtype=torch.bool, device=hidden.device)
        lookup_elements = 0
        for frame_id, (start, end) in plan.active_ranges.items():
            refs = plan.reference_map[frame_id]
            if not refs:
                continue
            spans = tuple((n + a, n + b) for a, b in refs)
            km = torch.cat([ka[:, :, a:b] for a, b in spans], dim=2)
            vm = torch.cat([values[:, :, a:b] for a, b in spans], dim=2)
            row = F.scaled_dot_product_attention(qa[:, :, start:end], km, vm, scale=width**-0.5)
            expected[:, start:end] = row.transpose(1, 2).flatten(2)
            valid[:, start:end] = True
            lookup_elements += (end - start) * km.shape[2] * heads

        delta = expected - v[:, :n]
        delta_norm = delta.float().norm(dim=-1, keepdim=True) / (hidden.shape[-1] ** 0.5)
        sigma = plan.active_sigmas.to(device=hidden.device, dtype=torch.float32)[None, :, None]
        sigma = sigma.expand(hidden.shape[0], -1, -1)
        gate_in = torch.cat((sigma, delta_norm), dim=-1).float()
        gate = torch.sigmoid(self.gate(gate_in))
        apply = valid & plan.generation_mask.to(device=hidden.device)
        residual = gate * self.up(F.silu(self.down(delta.float())))
        residual = residual.masked_fill(~apply[..., None], 0).to(hidden.dtype)
        corrected = hidden.clone()
        corrected[:, :n] = corrected[:, :n] + residual
        if plan.correction is not None and not plan.correction.collect:
            return corrected, None
        # Keep scalar diagnostics out of the gradient graph. Only the sparse
        # post-correction logits and the real attention output train the residual.
        with torch.no_grad():
            histogram = gate.new_empty(0, dtype=torch.long)
            if plan.correction is not None and plan.correction.profile:
                bins = (gate * 10).long().clamp_max_(9)
                histogram = ((bins == torch.arange(10, device=gate.device)) & apply[..., None]).sum((0, 1))
            denom = apply.sum().clamp_min(1)
            diagnostics = CorrectionDiagnostics(
                residual,
                (gate.squeeze(-1) * apply).sum().float() / denom,
                gate.masked_fill(~apply[..., None], torch.inf).amin().nan_to_num(posinf=0.0),
                gate.masked_fill(~apply[..., None], -torch.inf).amax().nan_to_num(neginf=0.0),
                residual.float().norm(),
                hidden[:, :n].float().norm(),
                apply.sum().to(dtype=torch.float32),
                torch.tensor(float(lookup_elements), device=hidden.device),
                histogram,
            )
        return corrected, diagnostics


def _split(value: Tensor, heads: int) -> Tensor:
    return value.unflatten(-1, (heads, -1)).transpose(1, 2)


def sparse_attention_scores(
    q: Tensor,
    k: Tensor,
    heads: int,
    plan: JointAttention,
    pairs: Tensor | None,
    relations: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Return positive then fixed-negative logits without a dense score matrix."""
    if pairs is None:
        empty = q.new_empty((0, 0), dtype=torch.float32)
        return empty, torch.empty((0, 0), dtype=torch.bool, device=q.device)
    if relations is None or pairs.ndim != 2 or pairs.shape[1] < 2 or relations.shape != (pairs.shape[0],):
        raise ValueError("Expected score pairs [N,2+negatives] and one relation per row")
    if pairs.dtype not in (torch.int32, torch.int64) or relations.dtype not in (torch.int32, torch.int64):
        raise ValueError("Score indices and relations must be integers")
    if q.shape[0] != 1 or q.shape != k.shape or q.shape[-1] % heads:
        raise ValueError("Sparse score supervision currently requires one aligned sample")
    if pairs.shape[0] == 0:
        shape = (0, pairs.shape[1] - 1)
        return q.new_zeros(shape, dtype=torch.float32), torch.zeros(shape, dtype=torch.bool, device=q.device)
    relations = relations.to(q.device)
    if not torch.all((relations == 0) | (relations == 1)):
        raise ValueError("Relations must be 0 (Active-Memory) or 1 (Active-Active)")
    n, total = plan.active_count, plan.valid_count
    width = q.shape[-1] // heads
    qr = _split(apply_rotary_emb(q[:, :n], plan.relative_pe, plan.rope_type), heads)
    kr = _split(apply_rotary_emb(k[:, :n], plan.relative_pe, plan.rope_type), heads)
    qa = _split(apply_rotary_emb(q[:, :total], plan.actual_pe, plan.rope_type), heads)
    ka = _split(apply_rotary_emb(k[:, :total], plan.actual_pe, plan.rope_type), heads)
    rows = pairs.to(device=q.device, dtype=torch.long)
    query, candidates = rows[:, 0], rows[:, 1:]
    valid = ((query >= 0) & (query < n))[:, None] & (candidates >= 0) & (candidates < total)
    valid &= torch.where(relations[:, None] == 0, candidates >= n, candidates < n)
    am_allowed = torch.zeros_like(valid)
    for frame_id, (start, end) in plan.active_ranges.items():
        owns_query = (query >= start) & (query < end)
        for mem_start, mem_end in plan.reference_map[frame_id]:
            am_allowed |= owns_query[:, None] & (candidates >= n + mem_start) & (candidates < n + mem_end)
    valid &= (relations[:, None] == 1) | am_allowed
    safe_q = query.clamp(0, max(n - 1, 0))
    safe_k = candidates.clamp(0, max(total - 1, 0))
    q_actual, q_relative = qa[:, :, safe_q], qr[:, :, safe_q]
    k_actual = ka[:, :, safe_k]
    k_relative = kr[:, :, safe_k.clamp_max(max(n - 1, 0))]
    choose_actual = (relations == 0)[None, None, :, None]
    q_rows = torch.where(choose_actual, q_actual, q_relative)
    k_rows = torch.where(choose_actual[..., None], k_actual, k_relative)
    scores = (q_rows.unsqueeze(3).float() * k_rows.float()).sum(-1).mean(1).squeeze(0) * (width**-0.5)
    return scores.masked_fill(~valid, 0), valid


def _attention_forward(
    attn: nn.Module,
    x: Tensor,
    context: Tensor | None = None,
    mask: Tensor | None = None,
    pe: Tensor | None = None,
    k_pe: Tensor | None = None,
    perturbation_mask: Tensor | None = None,
    all_perturbed: bool = False,
) -> Tensor:
    """Native LTX attention with an H-space correction before the real Q/K/V."""
    from hicod.attention import JointAttention

    if not isinstance(mask, JointAttention) or mask.correction is None or context is not None or all_perturbed:
        return attn._hicod_original_forward(x, context, mask, pe, k_pe, perturbation_mask, all_perturbed)
    runtime = mask.correction

    # Only the initial profiled forward synchronizes. Checkpoint replay does no timing.
    def tick():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        return time.perf_counter()

    measure = runtime.profile and runtime.timings is None
    if measure:
        start = tick()
    # The two projections see identical LoRA dropout masks and consume one native
    # projection's worth of RNG. Lookup and sparse scoring draw no random numbers.
    replay = attn.training and getattr(attn, "_hicod_dropout", False)
    with torch.random.fork_rng(devices=[x.device] if x.is_cuda else [], enabled=replay):
        v0 = attn.to_v(x)
        q0, k0 = attn.q_norm(attn.to_q(x)), attn.k_norm(attn.to_k(x))
    if measure:
        projected = tick()
    if runtime.collect:
        # Only the margin baseline is stopped. E still receives the original Q0/K0/V0.
        with torch.no_grad():
            before, before_valid = sparse_attention_scores(
                q0, k0, attn.heads, mask, runtime.score_pairs, runtime.score_relations
            )
    if measure:
        scored = tick()
    corrected, diag = runtime.corrector(x, q0, k0, v0, mask, attn.heads)
    if measure:
        corrected_at = tick()
    v1 = attn.to_v(corrected)
    q1, k1 = attn.q_norm(attn.to_q(corrected)), attn.k_norm(attn.to_k(corrected))
    if measure:
        reprojected = tick()
    if runtime.collect:
        after, after_valid = sparse_attention_scores(
            q1, k1, attn.heads, mask, runtime.score_pairs, runtime.score_relations
        )
    if measure:
        runtime.timings = {
            "qkv0_s": projected - start,
            "lookup_residual_s": corrected_at - scored,
            "qkv1_s": reprojected - corrected_at,
            "sparse_score_s": scored - projected + tick() - reprojected,
        }
    out = attn.masked_attention_function(q1, k1, v1, attn.heads, mask)
    if attn.to_gate_logits is not None:
        gates = 2.0 * torch.sigmoid(attn.to_gate_logits(corrected))
        out = (out.view(*out.shape[:2], attn.heads, attn.dim_head) * gates.unsqueeze(-1)).flatten(2)
    if perturbation_mask is not None:
        out = out * perturbation_mask + v1 * (1 - perturbation_mask)
    if not runtime.collect:
        return attn.to_out(out)
    assert diag is not None
    runtime.capture = (
        before,
        after,
        before_valid,
        after_valid,
        diag.gate_mean,
        diag.gate_min,
        diag.gate_max,
        diag.correction_norm,
        diag.hidden_norm,
        diag.valid_queries,
        diag.lookup_elements,
        diag.gate_histogram,
    )
    return attn.to_out(out)


def install_corrections(net: nn.Module, cfg: dict) -> nn.ModuleDict:
    """Attach correction parameters to a loaded LTX net and wrap selected attn1 modules."""
    allowed = {"enabled", "blocks", "rank", "gate_bias"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown correction options: {sorted(unknown)}")
    enabled = cfg.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("correction.enabled must be boolean")
    blocks = tuple(cfg.get("blocks", ())) if enabled else ()
    if enabled and not blocks:
        raise ValueError("Enabled correction requires at least one block")
    if len(set(blocks)) != len(blocks) or any(type(i) is not int or i < 0 or i >= net.num_blocks for i in blocks):
        raise ValueError("Correction blocks must be unique valid indices")
    rank = cfg.get("rank", 32)
    gate_bias = cfg.get("gate_bias", -2.0)
    if type(rank) is not int or rank < 1:
        raise ValueError("correction.rank must be a positive integer")
    if type(gate_bias) not in (int, float) or not math.isfinite(gate_bias):
        raise ValueError("correction.gate_bias must be finite")
    existing = getattr(net, "hicod_corrections", None)
    if existing is not None:
        if tuple(map(int, existing.keys())) != blocks:
            raise ValueError("Corrections are already installed with a different block list")
        return existing
    modules = nn.ModuleDict()
    for index in blocks:
        attention = net.transformer_blocks[index].attn1
        attention._hicod_dropout = any(
            isinstance(module, nn.Dropout) and module.p
            for layer in (attention.to_q, attention.to_k, attention.to_v)
            for module in layer.modules()
        )
        modules[str(index)] = MemoryCorrector(attention.to_q.in_features, rank, gate_bias).to(
            device=attention.to_q.weight.device, dtype=torch.float32
        )
        if not hasattr(attention, "_hicod_original_forward"):
            attention._hicod_original_forward = attention.forward
            attention.forward = MethodType(_attention_forward, attention)
    net.add_module("hicod_corrections", modules)
    return modules
