# Stage 2 training and evaluation

Stage 2 continues a Stage 1 video LoRA. A selected self-attention block reads
nearby observations, adjusts generated Active features and uses the adjusted
Q/K/V in the real joint attention. One draw runs one DiT prediction and one
backward through the sum of flow matching and attention supervision.

## Before training

Run commands from the checkout root. Paths passed to the project are relative
to that root. Follow the [data guide](training.md#datasets) and keep the same
source groups and validation IDs across stages. The default four roots are
`dataset/videos`, `dataset/captions`, `cache/videos` and `cache/captions`.
Each contains `121f` and `longvideos`. A filename cannot prove that two
UUID-only clips came from different originals. Supply the same verified
`data.groups` or manifest to both stages when that information is available.

```bash
python train.py --stage stage2 --check-data
python train.py --stage stage2 --simulate 35000
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python tests/test_stage2.py
```

The inventory checks every quartet's names and status, then a bounded set of
payloads. The simulation uses synthetic lengths, including boundary cases.
The CPU tests construct a one-block FP32 LTX with PEFT without loading weights.

For a limited backward without a trained adapter, use the verification-only
flag below. Named samples require `--allow-partial` and their original split.
This example needs the named Long clip and its three matching files.

```bash
python train.py --stage stage2 --dry-run --allow-random-init --allow-partial \
  --sample longvideos/m6mRtshNxQw_0034227_0037827 --case 32:8 --case 32:16
python train.py --stage stage2 --validate --allow-random-init --validation-limit 1
```

Each case uses `STEP:K` or `STEP:K:WINDOW_INDEX:OFFSET`. K accepts a positive
integer or `full`. Indices start at zero. A forced case must fit the real window.
Dry runs clear gradients after each case. Verification creates no optimizer or
run directory. Staging and partial inventory flags are restricted to verification.

## Sampling and input

[stage2.yaml](../configs/stage2.yaml) contains pilot values. The global
timeline comes from the hierarchical section of [inference.yaml](../configs/inference.yaml).
For T valid latents, initial depth D, insertion interval I and final length S,
the last update ends at E = D × I + S. At step t in [0, E), frame i with birth
depth b has sigma (E − t) / (b × I + S). The window is formed on the global
Active IDs at the current depth. A partial window reduces context without
changing birth, sigma, the depth threshold or global reference ownership.
Training mixes each clean target with independent noise at that sigma. It
does not roll out earlier predictions. The prompt sigma controls text AdaLN.

1. Draw a source by weight, then an eligible state and a uniform eligible
   original within it. Short is restricted to the last N steps at depth zero.
2. At positive depth, choose the entry step with `entry_probability` when
   progress steps exist. Otherwise use the available steps. Depth zero uses
   separate entry, progress and late states.
3. Draw a feasible K policy, a uniform compatible window and a uniform
   consecutive offset. The full policy includes real short tails. Impossible
   options are counted and eligible weights are renormalized. All-zero or
   invalid weight groups fail. Each epoch draws with replacement.
4. Build the union of Active and selected Memory IDs. Crop observed RGB first
   and merge causal ranges with 27 latent frames of history. Keep original
   time and crop bounds when packing. The full target stays on CPU and only
   the selected Active targets move to the accelerator.

For each permitted side of radius r > 0, sparse mode keeps the distinct
distances 1, max(1, floor(r/2)) and r. Shared midpoints are packed once.
Pooling uses the next power of two above distance and clips edge cells.
At depth zero each Active retains its spatial observation and Memory is empty.
Hierarchical inference uses all permitted Memory. Setting `memory: full` in
the training configuration provides a full-context comparison.

## What receives gradients

The corrector uses the native normalized Q/K and actual RoPE over allowed
Memory keys only. It subtracts the Active value from the retrieved value
and passes this difference through a low-rank SiLU projection. A sigmoid
gate reads the query sigma and RMS difference. The up projection starts at
zero. Only generated Active rows with references receive this residual.
A second projection of the corrected hidden state supplies the Q/K/V of the
single joint softmax. Active pairs use rank-based RoPE and Memory edges use
actual time and position. The original head gate, output projection and
remaining block operations are preserved.

[Matching](../training/stage2/matching.py) builds clean-latent pseudo-labels.
Mutual matches, spatial separation, similarity thresholds and a cycle through
another Active constrain candidates. Observed candidates map to actual
compressed cells. A cell without an unambiguous negative can still provide
context. The gate and generation path are independent of these labels.

The [objective](../training/stage2/objective.py) compares head-mean scaled logits.
The hardest negative among the fixed candidates is selected before correction
and held fixed for both scores. For detached initial margin b the target is
min(μ, b + δ) below μ and max(μ, b − tolerance) otherwise. The loss is the
squared positive shortfall of the corrected margin. It is confidence-normalized
within each block and averaged over valid blocks, separately for Active to
Memory (AM) and Active to Active (AA). Empty relations contribute zero. The
total is generated-region flow loss plus λ_AM times AM plus λ_AA times AA.

| Comparison | correction.enabled | loss.lambda_am | loss.lambda_aa |
| --- | --- | --- | --- |
| Original Memory path | false | 0 | 0 |
| Correction trained by flow only | true | 0 | 0 |
| Flow and AM | true | positive | 0 |
| Flow, AM and AA | true | positive | positive |

Keep `matching.enabled` on for attention supervision. Set both weights to zero
when disabling matching. Each ablation starts in a separate output directory.

## Training and checkpoints

Review the source and depth weights, K mixture, late length, block IDs, rank,
matching criteria, loss weights, learning rates, accumulation, validation
budget and epoch count before starting. The pilot uses 23,000 draws, one
video per microbatch and accumulation 4 for 5,750 updates per epoch. A final
short group divides by its actual size. The best checkpoint minimizes mean
held-out generated-region flow loss. The constant learning-rate scheduler,
optimizer, RNG, cursor and data signature are in the paired `.pt` file.

Set `STAGE1_ADAPTER` to a project-relative Stage 1 `.safetensors` path.
Check it before choosing the training command. A fresh run requires an empty
output directory. Stage 1 optimizer state stays separate.

```bash
python train.py --stage stage2 --stage1-adapter "${STAGE1_ADAPTER:?}" --dry-run
python train.py --stage stage2 --stage1-adapter "${STAGE1_ADAPTER:?}" --validate --validation-limit 1
```

The following commands perform optimizer updates. Choose one per run.

```bash
# Start a fresh run
python train.py --stage stage2 --stage1-adapter "${STAGE1_ADAPTER:?}" --output-dir outputs/stage2

# Continue an interrupted run
python train.py --stage stage2 --resume outputs/stage2/last.safetensors --output-dir outputs/stage2
```

Use the same settings and matching checkpoint pair for resume. Preserve file
timestamps when moving the data. Increase the total `--epochs` to continue
past an already completed budget. To branch from a best checkpoint, use an
empty output directory. A Stage 2 `.safetensors` contains the LoRA, correction,
model and schedule metadata needed for inference. Loading checks all required
weights and the hierarchical schedule. A LoRA-only adapter uses its old path.

## Fixed validation and inference

```bash
CKPT=outputs/stage2/best.safetensors
python train.py --stage stage2 --resume "$CKPT" --validate --validation-limit 2
python train.py --stage stage2 --resume "$CKPT" --validate --validation-limit 1 --diagnose --contrast zero
python infer.py --pipeline hierarchical --checkpoint "$CKPT" --input inputs/sample.mp4 --output outputs/stage2_demo.mp4
```

A checkpoint can evaluate a subset of the fixed validation originals recorded
when training started. Zero as a limit requests all held-out originals. Keep
the recorded policy and membership for comparisons. Track fixed negatives
and dynamic hard negatives separately. A positive control-minus-normal flow
difference favors the normal path. Report denominators with both wrong-to-right
and right-to-wrong rates. New and existing frames are grouped by birth within
the current depth. Only the entry step actually inserts the new frames.

Only explicit diagnostic validation runs an extra prediction. Choose `zero`
to bypass the residual, `shuffle` to reverse the packed Memory content at fixed
positions, or `full` to add omitted Memory with common inputs held fixed.
No-memory cases skip the control. The forward timings include different
diagnostic work, and whole-draw peaks may include VAE encoding. Use paired
runs and repeated measurements for performance claims. Gate histograms count
eligible generated tokens in ten equal-width bins on [0,1]. No matcher,
target or auxiliary score collection is needed at inference.
