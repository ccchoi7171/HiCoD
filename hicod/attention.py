"""Relation-dependent LTX RoPE and one softmax per query, without a dense production mask."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ltx_core.model.transformer.rope import LTXRopeType, apply_rotary_emb
from torch import Tensor

if TYPE_CHECKING:
    from hicod.correction import CorrectionRuntime

Span = tuple[int, int]
RoPE = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class JointAttention:
    """One window. Active and memory spans are local to their respective sequences."""

    relative_pe: RoPE
    actual_pe: RoPE
    active_ranges: dict[int, Span]
    memory_ranges: dict[int, Span]
    reference_map: dict[int, tuple[Span, ...]]
    rope_type: LTXRopeType
    backend: str = "sdpa"
    generation_mask: Tensor | None = None
    active_sigmas: Tensor | None = None
    correction: CorrectionRuntime | None = None

    @cached_property
    def rows(self) -> tuple[tuple[Span, tuple[Span, ...]], ...]:
        """Translate memory offsets once. Only the same memory frame can attend to itself."""
        for ranges in (self.active_ranges, self.memory_ranges):
            cursor = 0
            for start, end in ranges.values():
                if start != cursor or start >= end:
                    raise ValueError("Frame spans must partition the sequence in token order")
                cursor = end
        if not self.active_ranges or self.active_ranges.keys() != self.reference_map.keys():
            raise ValueError("Expected one reference list per active frame")
        if self.active_ranges.keys() & self.memory_ranges.keys():
            raise ValueError("An active frame cannot also be a memory frame")
        n = self.active_count
        owners: dict[Span, list[Span]] = {span: [] for span in self.memory_ranges.values()}
        rows = []
        for i, span in self.active_ranges.items():
            refs = self.reference_map[i]
            if len(set(refs)) != len(refs) or any(r not in owners for r in refs):
                raise ValueError("Invalid or duplicate memory reference")
            for r in refs:
                owners[r].append(span)
            rows.append((span, ((0, n), *((n + a, n + b) for a, b in refs))))
        for (a, b), active in owners.items():
            own = (n + a, n + b)
            rows.append((own, (*active, own)))
        return tuple(rows)

    @cached_property
    def active_count(self) -> int:
        return sum(b - a for a, b in self.active_ranges.values())

    @cached_property
    def valid_count(self) -> int:
        return self.active_count + sum(b - a for a, b in self.memory_ranges.values())

    @cached_property
    def dense_mask(self) -> Tensor:
        """Boolean permission matrix for small reference checks only."""
        n = self.valid_count
        mask = torch.zeros((n, n), dtype=torch.bool, device=self.actual_pe[0].device)
        for (start, end), keys in self.rows:
            for a, b in keys:
                mask[start:end, a:b] = True
        return mask


def _reference(qr: Tensor, kr: Tensor, qa: Tensor, ka: Tensor, v: Tensor, plan: JointAttention) -> Tensor:
    n = plan.active_count
    scores = qa.float() @ ka.float().transpose(-2, -1)
    scores[..., :n, :n] = qr.float() @ kr.float().transpose(-2, -1)
    scores = scores * (qa.shape[-1] ** -0.5)
    weights = scores.masked_fill(~plan.dense_mask, -torch.inf).softmax(-1)
    return (weights @ v.float()).to(v.dtype)


def _sdpa(qr: Tensor, kr: Tensor, qa: Tensor, ka: Tensor, v: Tensor, plan: JointAttention) -> Tensor:
    """Gather only legal keys. For active rows, dot [Qr,Qa] with [Kr,0] or [0,Ka].

    Zero-extending V keeps flash-compatible equal head widths. Scaling still
    uses the original head width. Each row makes a single differentiable SDPA
    call including all of its keys, so no external LSE gradients are needed.
    """
    n = plan.active_count
    width = qa.shape[-1]
    scale = width**-0.5
    if n == plan.valid_count:
        return F.scaled_dot_product_attention(qr, kr, v, scale=scale)

    active_keys = F.pad(kr, (0, width))
    outputs = []
    for (start, end), keys in plan.rows:
        if start < n:
            if len(keys) == 1:
                out = F.scaled_dot_product_attention(qr[:, :, start:end], kr, v[:, :, :n], scale=scale)
            else:
                q = torch.cat((qr[:, :, start:end], qa[:, :, start:end]), dim=-1)
                memory_keys = torch.cat([ka[:, :, a:b] for a, b in keys[1:]], dim=2)
                k = torch.cat((active_keys, F.pad(memory_keys, (width, 0))), dim=2)
                values = torch.cat([v[:, :, a:b] for a, b in keys], dim=2)
                out = F.scaled_dot_product_attention(q, k, F.pad(values, (0, width)), scale=scale)[..., :width]
        else:
            k = torch.cat([ka[:, :, a:b] for a, b in keys], dim=2)
            values = torch.cat([v[:, :, a:b] for a, b in keys], dim=2)
            out = F.scaled_dot_product_attention(qa[:, :, start:end], k, values, scale=scale)
        outputs.append(out)
    return torch.cat(outputs, dim=2)


def joint_attention(q: Tensor, k: Tensor, v: Tensor, heads: int, plan: JointAttention) -> Tensor:
    """LTX masked backend after QK normalization, before head gates and output projection.

    Inputs [B,T,H*D] may have a common, right-padded suffix. Never evaluate
    padded queries or include them as keys. Heterogeneous windows run separately.
    """
    n, total = plan.active_count, plan.valid_count
    if total > q.shape[1] or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV sequences do not match the window")
    if plan.backend not in ("sdpa", "reference"):
        raise ValueError("Expected sdpa or reference attention")

    def split(x: Tensor) -> Tensor:
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    qr, kr = (split(apply_rotary_emb(x[:, :n], plan.relative_pe, plan.rope_type)) for x in (q, k))
    qa, ka = (split(apply_rotary_emb(x[:, :total], plan.actual_pe, plan.rope_type)) for x in (q, k))
    attend = _sdpa if plan.backend == "sdpa" else _reference
    result = attend(qr, kr, qa, ka, split(v[:, :total]), plan).transpose(1, 2).flatten(2)
    return F.pad(result, (0, 0, 0, q.shape[1] - total)) if total < q.shape[1] else result
