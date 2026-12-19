# Stage 2 training and evaluation

Stage 2 continues a Stage 1 video LoRA. A small predictor estimates how
changing each permitted source group's attention logit would affect the
current window's generated-region flow loss. Each draw chooses Measurement
or Revision and makes one DiT prediction and one ordinary backward. The
direct observation K/V path stays active in both modes.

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
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
python tests/test_utility_math.py
python tests/test_utility_ltx.py
python tests/test_stage2.py  # v1 regression
```

The inventory checks every quartet's names and status, then a bounded set of
payloads. Without length metadata it scans Long MP4 headers for boundary
cases. Training resolves missing frame counts on four CPU threads before
loading the model and retains them only in process. Each draw still checks
all four input file stamps and verifies the decoded frame count. The simulation uses synthetic lengths, including boundary cases.
The CPU tests cover FP64 reference gradients, perturbations and small FP32
LTX models with PEFT. Optimizer updates in these tests use only those tiny models.

For a limited backward without a trained adapter, use the verification-only
flag below. Named samples require `--allow-partial` and their original split.
This example needs the named Long clip and its three matching files.

```bash
for mode in measurement revision; do
  python train.py --stage stage2 --dry-run --allow-random-init --allow-partial \
    --sample longvideos/m6mRtshNxQw_0034227_0037827 --utility-mode "$mode" \
    --case 32:8 --case 33:8 --case 32:16
done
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

The pilot source weights allocate 20% to Short late draws (4,600 expected
per epoch) and 80% to Long. Conditional Long weights allocate 10% each to
depths 5 through 1 and depth-zero entry, 20% to progress and 20% to the
last eight steps. Positive-depth entry probability is 0.25. The K policy
mixes 8, 16 and full at 70%, 20% and 10% before feasibility filtering.
For a future Stage 1 mixing experiment, use the same CPU `epoch_plans`
or `plan_case` to select aligned `ids` and `sigmas`, then call the common
`training_pair` with Active crops only and no temporal Memory. The existing
Stage 1 sampler and mixture remain the defaults.

## Gradient-supervised reference utility

At the selected video self-attention blocks (pilot block 23, zero based),
[UtilityLayout](../hicod/utility.py) assigns one group to every key. In
`split` mode each Active time has observed and generated groups. The
`frame` alternative uses one group per Active. Each packed Memory frame
has its own group, even when shared by two owners. Invalid or empty groups,
observed queries, Memory queries and padding never receive a shift.
An Active with no Memory references keeps its original attention.

The width-32 shared MLP takes normalized query features, group means of
K and V, the mean of permitted Memory summaries, signed log time difference,
source kind, log compression and query/source sigma. Observed and Memory
source sigmas are zero. A mixed frame uses its mean token sigma. The last
linear layer starts at zero. The predictor only sees current block inputs.
Memory features can carry indirect information through preceding blocks.

The native QK normalization and relationship-specific RoPE precede a
single softmax over legal keys. Active-to-Active uses relative positions.
All Memory relations use actual positions. [SDPA](../hicod/attention.py)
gathers legal keys and adds a head-shared bias in query chunks of 128,
keeping the original head scale. Storage for one expanded mask is
`[1,1,chunk,legal_keys]`. The group tensors are FP32. CUDA BF16 casts the
expanded mask at the SDPA boundary. The dense backend is for small tests.

Let g be the partial derivative of the normalized per-draw flow loss F with
respect to the group shift at zero. For one query, a group's g sums
`p_j * dot(dF/dH, V_j - H)` over its keys and heads. Summing g over all
permitted groups gives zero. A positive value of −g predicts improvement
for an infinitesimal increase. A small group mass can attenuate this signal.

* **Measurement** uses `b = 2 λ c (u − stopgrad(u)) / N` and
  `loss_train = F(b) + λ sum(u²)/N` on valid pairs. N counts each
  block/query/group once across the draw. At zero forward bias, the extra
  derivative is `2 λ (u + c g) / N`. This matches the first derivative of
  the explicit MSE against a frozen −c g, including through shared LoRA
  features. Its scalar value differs. The training log separates
  `loss_fm`, `weighted_u2` and `loss_train`. Only explicit diagnostics
  compute `utility_mse`.
* **Revision** uses `b = β tanh(u)` and `loss_train = F(b)`. The actual
  attention shift trains the predictor and LoRA. Inference and validation
  use Revision. `beta: 0` bypasses the shift. `enabled: false` omits the
  predictor from a new run. Empty Memory or zero valid pairs use FM alone.

The pilot samples Measurement with probability 0.5 on Memory draws from a
deterministic draw seed. `loss_weight` (λ), `beta` (β) and `target_scale`
(c) start at 1. Fixed positive c changes target units and scales only the
Measurement bias coefficient. Choose it jointly with β. Inspect gradient
norms, zero fractions and quantiles before increasing it. External gradient
accumulation divides the whole scalar once. Checkpoint replay returns
auxiliary tensors explicitly and never adds a second penalty.

## Training and checkpoints

Review the source and depth weights, K mixture, late length, block IDs, grouping,
MLP width, mode probability, λ, c, β, learning rates, accumulation, validation
budget and epoch count before starting. The pilot uses 23,000 draws, one
video per microbatch and accumulation 4 for 5,750 updates per epoch. A final
short group divides by its actual size. The best checkpoint minimizes mean
held-out Revision generated-region flow loss. The constant learning-rate scheduler,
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
empty output directory. A Stage 2 `.safetensors` stores LoRA, `utility.*` tensors and
version 2 metadata for the predictor, base model and hierarchical schedule.
Version 1 adapters remain available for legacy inference. The old
`matching.py` and `objective.py` are isolated experiments. Loading checks all required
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
the recorded policy and membership for comparisons. New and existing
frames are grouped by birth within the current depth. Only its entry step
inserts new frames. Standard validation is no-grad and restores RNG state.

### Optional held-out interventions

Use one `--contrast` with `--validate --diagnose` per invocation. These are
additional, frozen predictions on the same window, text, noise and mask.
No-memory windows skip the intervention. Choose a small validation limit.

| Control | Only change | Interpretation |
| --- | --- | --- |
| `zero` | Set every valid bias to zero | Positive control-minus-normal FM favors the learned bias |
| `shuffle` | Rotate whole Memory frames within identical compression and token shapes | Tests direct content at unchanged positions and ownership |
| `summary` | Replace the explicit summary by the earliest permitted frame, or zero for a single reference | Keeps K/V and previous-block features. Tests only the explicit input |
| `full` | Add omitted legal Memory while preserving common inputs | Measures the sparse-context approximation |
| `new_observed`, `new_generated` | Add δ to one class of new keys for existing queries | Reports existing-frame FM at entry and progress. Requires split groups |
| `gradient` | Use a zero leaf bias under a local grad-enabled context | Measures g, actual MSE, zero baseline, sign and rank. Parameters are frozen |
| `perturb` | Probe both signs of δ at the strongest absolute gradients | Reports −δg and actual FM decreases, near-zero count and average-rank Spearman |

`validation.probes` bounds the number of coordinates (two calls each).
`validation.delta` is a logit shift. Perturbation uses a separate no-grad
zero baseline to account for kernel differences. Near-zero values are
excluded from sign and rank scores. Constant ranks give a null correlation.
The reported mass profile samples one generated query per owner and block.
These local diagnostics cannot establish long-rollout video quality.
