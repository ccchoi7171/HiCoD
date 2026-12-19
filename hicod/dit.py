"""One HiCoD video window, shared by training and inference. No sampling policy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.model.transformer import Modality, TokenTimesteps
from torch import Tensor, nn

from hicod.attention import JointAttention, Span, joint_attention

if TYPE_CHECKING:
    from ltx_core.model.transformer.transformer_args import TransformerArgs

    from hicod.memory import MemoryInput, ObservationMemoryBank
    from models.ltx import LTXVideo


@dataclass(frozen=True)
class JointInput:
    """Active frames in caller order followed by unique chronological memory tokens.

    Relative bounds cover actives only. Actual bounds and keyframe flags cover
    the full sequence. Frame ranges map original IDs to half-open output spans.
    """

    tokens: Tensor
    active_ranges: dict[int, Span]
    relative_positions: Tensor
    actual_positions: Tensor
    keyframes_mask: Tensor
    timesteps: TokenTimesteps
    generation_mask: Tensor  # [1,N] False for observations and memory
    canvas_shape: torch.Size  # [1,C,K,H,W]
    memory: MemoryInput | None

    @property
    def active_count(self) -> int:
        return self.relative_positions.shape[2]

    @property
    def sigmas(self) -> Tensor:
        return self.timesteps.values[0, 1:]


def prepare_joint_input(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    active: Tensor,
    frame_ids: tuple[int, ...],
    sigmas: Tensor,
    memory: MemoryInput | None = None,
    *,
    active_only: bool = False,
) -> JointInput:
    """Restore observations over current [1,C,K,H,W] samples. Sigmas follow caller order.

    An active-only bank already contains exactly the selected observations in
    chronological order. Its local offsets never replace the original frame IDs.
    """
    ids = tuple(frame_ids)
    if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected unique valid original frame indices")
    if active_only:
        if memory is not None:
            raise ValueError("An active-only observation bank cannot provide memory")
        if len(ids) != bank.num_frames or len(ids) != bank.latent.shape[1] or ids != tuple(sorted(ids)):
            raise ValueError("Expected one packed observation per strictly increasing original frame index")
    elif max(ids) >= bank.num_frames:
        raise ValueError("Original frame index outside the observation bank")
    if active.shape != (1, bank.latent.shape[0], len(ids), *bank.canvas_size) or not active.is_floating_point():
        raise ValueError("Active canvas must be floating [1,C,K,H,W] matching the bank")
    if model.scale_factors != bank.scale_factors or model.patchifier.patch_size != (1, 1, 1):
        raise ValueError("Observation bank and LTX video grid must match")
    active = active.to(device=model.device)
    sigmas = sigmas.to(device=active.device, dtype=torch.float32)
    if sigmas.shape != (len(ids),) or not ((sigmas >= 0) & (sigmas <= 1)).all():
        raise ValueError("Expected one finite flow sigma in [0,1] per active latent")
    order = torch.tensor(ids, device="cpu")
    crop = bank.latent if active_only else bank.latent.index_select(1, order.to(bank.latent.device))
    crop = crop.to(active)
    state = model.spatial_state([crop], [bank.box], canvas_size=bank.canvas_size, fps=bank.fps, frame_ids=order)
    generated = state.denoise_mask.tensor.squeeze(-1).bool()
    tokens = torch.where(generated.unsqueeze(-1), model.patchify(active), state.clean_latent)
    actual, keyframes = state.positions, state.keyframes_mask

    # Rank by real time without permuting caller tensors. Only a true L0 has
    # the causal one-RGB-frame cell. Non-initial windows use consecutive full cells.
    ranks = order.argsort().argsort() + int(0 not in ids)
    relative, _ = model.positions(active, bank.fps, frame_ids=ranks)
    size = active.shape[-2] * active.shape[-1]
    ranges = {i: (j * size, (j + 1) * size) for j, i in enumerate(ids)}
    # LTX Flexible uses flow sigma directly before the model's own timestep
    # multiplier. Index zero is shared by observed pixels and all memory.
    indices = torch.arange(1, len(ids) + 1, device=active.device).repeat_interleave(size)[None]
    timesteps = TokenTimesteps(torch.nn.functional.pad(sigmas, (1, 0))[None], indices * generated, zero_index=0)
    if memory is not None:
        if memory.reference_map.keys() != ranges.keys() or memory.tokens.shape != (
            1,
            memory.token_count,
            active.shape[1],
        ):
            raise ValueError("Memory must describe the same window and latent channels")
        if memory.token_count:
            tokens = torch.cat((tokens, memory.tokens.to(tokens)), dim=1)
            actual = torch.cat((actual, memory.positions.to(actual)), dim=2)
            timesteps = timesteps.pad_tokens(memory.token_count)
            generated = torch.nn.functional.pad(generated, (0, memory.token_count))
            keyframes = torch.nn.functional.pad(keyframes, (0, 0, 0, memory.token_count))
    return JointInput(tokens, ranges, relative, actual, keyframes, timesteps, generated, active.shape, memory)


@dataclass(frozen=True)
class _IsolatedActives:
    tokens_per_frame: int


def _masked(q, k, v, heads, mask, *, fallback, unmasked):
    if isinstance(mask, JointAttention):
        return joint_attention(q, k, v, heads, mask)
    if isinstance(mask, _IsolatedActives):
        # Q/K already carry the normal rank-based RoPE. Treat frames as
        # separate batch rows only for self-attention, without a dense mask.
        rows = (x.reshape(-1, mask.tokens_per_frame, x.shape[-1]) for x in (q, k, v))
        return unmasked(*rows, heads).reshape_as(q)
    return fallback(q, k, v, heads, mask)


def _run_video_blocks(net: nn.Module, args: TransformerArgs) -> Tensor:
    enable_joint_attention(net)
    perturbations = BatchedPerturbationConfig.empty(1, net.num_blocks, args.x.device, args.x.dtype)
    result, _ = net._process_transformer_blocks(video=args, audio=None, perturbations=perturbations)
    return net._process_output(net.scale_shift_table, net.norm_out, net.proj_out, result.x, result.timestep_embedding)


def _forward_isolated(net: nn.Module, video: Modality, window: JointInput) -> Tensor:
    cells = window.canvas_shape[-2] * window.canvas_shape[-1]
    if video.latent.shape[1] != cells * len(window.active_ranges) or any(
        span != (i * cells, (i + 1) * cells) for i, span in enumerate(window.active_ranges.values())
    ):
        raise ValueError("Isolation requires one complete canvas per active frame")
    args = net.video_args_preprocessor.prepare(video, None)
    return _run_video_blocks(net, replace(args, self_attention_mask=_IsolatedActives(cells)))


def forward_with_memory(net: nn.Module, video: Modality, window: JointInput, backend: str) -> Tensor:
    """Use pinned LTX preprocessing, native checkpointed blocks and the original output head."""
    prep = net.video_args_preprocessor
    args = prep.prepare(video, None)
    rel = prep._prepare_positional_embeddings(
        window.relative_positions.to(video.latent.device),
        prep.inner_dim,
        prep.max_pos,
        prep.use_middle_indices_grid,
        prep.num_attention_heads,
        video.latent.dtype,
    )
    mem = window.memory
    if mem is None or not mem.token_count:
        raise ValueError("Memory attention requires nonempty memory")
    plan = JointAttention(
        rel,
        args.positional_embeddings,
        window.active_ranges,
        mem.frame_token_ranges,
        mem.reference_map,
        prep.rope_type,
        backend,
    )
    if plan.valid_count != video.latent.shape[1]:
        raise ValueError("Memory token ranges do not match the input sequence")
    # Pass the immutable plan through the block arguments, including checkpoint
    # recomputation. Disable the single default rotation, not QK normalization.
    args = replace(args, positional_embeddings=None, self_attention_mask=plan)
    return _run_video_blocks(net, args)


def enable_joint_attention(net: nn.Module) -> None:
    """Install the joint dispatch once per video block, retaining its native mask handler."""
    for block in net.transformer_blocks:
        attn = block.attn1
        handler = attn.masked_attention_function
        if isinstance(handler, partial) and handler.func is _masked:
            continue
        attn.masked_attention_function = partial(_masked, fallback=handler, unmasked=attn.attention_function)


def predict_joint(
    model: LTXVideo,
    window: JointInput,
    context: Tensor,
    context_mask: Tensor,
    *,
    prompt_sigma: Tensor | float,
    backend: str = "sdpa",
    isolate_actives: bool = False,
) -> Tensor:
    """Predict [1,active_tokens,C] velocities, zero outside generated cells.

    The prompt-side AdaLN requires one explicit global sigma. It is not
    inferred from the active timesteps or from any sampling schedule.
    For a no-memory diagnostic, isolate_actives blocks all cross-frame
    self-attention while preserving each frame's observations and positions.
    """
    if backend not in ("sdpa", "reference"):
        raise ValueError("Unknown joint attention backend")
    prompt_sigma = torch.as_tensor(prompt_sigma, dtype=torch.float32)
    if prompt_sigma.numel() != 1 or not ((prompt_sigma >= 0) & (prompt_sigma <= 1)).all():
        raise ValueError("Expected one finite prompt sigma in [0,1]")
    with_memory = window.memory is not None and window.memory.token_count > 0
    transformer_fn = None
    if isolate_actives:
        if window.memory is not None:
            raise ValueError("Active isolation requires a window without memory")
        transformer_fn = partial(_forward_isolated, window=window)
    elif with_memory:
        transformer_fn = partial(forward_with_memory, window=window, backend=backend)
    velocity = model(
        window.tokens,
        context=context,
        context_mask=context_mask,
        sigma=prompt_sigma,
        timesteps=window.timesteps,
        keyframes_mask=window.keyframes_mask,
        positions=window.actual_positions if with_memory else window.relative_positions,
        transformer_fn=transformer_fn,
    )
    n = window.active_count
    return velocity[:, :n].masked_fill(~window.generation_mask[:, :n, None], 0)
