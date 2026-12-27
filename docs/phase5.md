# Phase 5 · Architecture research

**2026-12-27 · Context-demand paper dropped (user).** #422 already covers most of what it adds:
per-token gated x0 and n-gram injections (close to LocalRecall), MUDD-gated attention writes (close
to ResidualGate) and tuned sliding windows (a fixed SpanCtrl). The paper's own Table 10 credits most
of its gain to learned constants. The faithful version would also replace #422's windows with full
document attention, confounding any result.

**2026-12-27 · [Projection value gate, seed 999](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/value-gate/docs/value-gate.md).**
All seven attention layers, 4,650 parameters. Loss −0.001563, time +31.999 s (+4.453%). Missed the
0.002 bar and cost 2–9x the estimated time; not expanded.

**2026-12-27 · [Progressive residual warmup grid, seed 999](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/prores/docs/prores.md). Closed.**
Five pairs. A ramp ending at step 32 was neutral (−0.000265); ramps ending at 63 or 126 cost
+0.0060 and +0.0064. Attention only cost +0.0082, MLP only +0.0026. Holding layers back during
#422's peak-learning-rate steps costs loss, as progressive MLP width did.

**2026-12-26 · [All seven attention layers, seed 999](https://github.com/x4ahmed/modded-nanogpt/blob/803038f/docs/context-demand.md).**
Loss fell by 0.001342 and time rose by 2.804%. The gain fell short of the
0.002 threshold for more seeds.

Should two tokens with the
same amount of visible context use equally sharp attention? A familiar
phrase and an unusual name may need different treatment. The first proposal
lets the model learn the difference using information it already looks up.
The other proposals remain untested.

## What stays fixed

The [RTX 5090 control](https://github.com/x4ahmed/modded-nanogpt/blob/f369135/docs/pr422-moe.md)
is `pr422-moe-baseline` at `f369135`. It keeps #414's 1,049 updates,
attention and training objective, with #422's top-1 MoE kernels and eight
1,024-wide experts per routed layer. The five stages process about 289M
tokens in total. [Upstream #422](https://github.com/KellerJordan/modded-nanogpt/pull/422)
also includes H100-specific attention, projection and communication changes.
Its 27.837 s result belongs to that full 8 × H100 stack.

[Phase 4](phase4.md) included 33 matched pairs. Canon-B with reuse and
fusion improved loss by 0.001540 but added 3.485% time across two pairs.
Skipping the final MLP on a quarter of tokens using a MUDD gate cost 0.038601
loss in a validation probe. The proposed n-gram predictor remained untested.
These results favor trying a small change inside existing attention operations.

## Ranked shortlist

### 1. Let local context control attention sharpness

[Context-Demand-Aware Control for N-gram Transformers](https://arxiv.org/pdf/2612.37972#page=9)
uses a learned n-gram signal to control attention span, distance bias, residual
updates and embedding recall. At 350M parameters and 20B tokens, Table 10
reports perplexity of 18.49 with learned constants, 18.14 with token-specific
control and 18.03 with further feedback. Most of the full gain over the
backbone came from controls that worked even with constants.

**Our adaptation.** At every attention layer (0, 1, 2, 3, 5, 8, 10), keep the visible tokens
fixed. [SSMax](https://github.com/KellerJordan/modded-nanogpt/pull/409)
already scales each query using the number of visible keys. Add a second
term based on the token's existing signed bigram and trigram embedding.
This changes how concentrated the attention weights are. It cannot directly
favor a nearby key over a distant one. That distinction is the main risk.

- Compute one bounded score per token with a shared 768-weight projection
  and tanh. Initialize the projection randomly and the 42 head coefficients
  to zero. Add coefficient × score inside the existing query-scale clamp.
  At initialization the model follows the original scaling rule.
- Keep the mask, attention kernel interface and MoE routing fixed. The
  extra projection costs 768 multiply-adds per token. The main cost risk is
  reading the embedding again and reducing gradients in the backward pass.
  The port uses 1/32 of the full n-gram table, so collisions may affect transfer.
- If it helps, compare against 42 learned constant offsets. If those work
  equally well, the experiment gives no evidence that the n-gram signal matters.

### 2. Filter what each source token contributes

[Abstention and Noise Filtering](https://arxiv.org/pdf/2609.22005#page=5)
reports a 0.0091 reduction in validation loss for a learned projection gate
at 124M non-embedding parameters, averaged over three paired seeds on 1.6B
FineWeb-Edu tokens. The gain over a model already using a sink logit was
0.0054 when the gate was added. These numbers come from a different model
and 48,800 AdamW updates.

**Our adaptation.** On layers 1 and 8, give each head a scalar gate computed
from its 64 projected value channels. Scale only that contextual value, then
add the existing gated token embedding unchanged. This allows attention to
retain token identity even when it suppresses contextual noise. The paper
gates the whole value. [PR #117](https://github.com/KellerJordan/modded-nanogpt/pull/117)
gated the attention output, and [#317](https://github.com/KellerJordan/modded-nanogpt/pull/317)
reported overlap with XSA. Layer 1 still uses XSA, so check for redundancy.
The two layers need 780 weights and biases in total. Fusing the reductions
with the existing value addition is important for runtime.

### 3. Reuse earlier keys and values to remove projection work

[DepthGraft](https://arxiv.org/pdf/2611.03142#page=7) reconstructs deep
keys and values from two earlier layers. Its evidence comes from 0.5B–16B
models and downstream tasks. NanoGPT training speed remains an open question.

**Our adaptation.** Start with one source. Layer 8 keeps its query and token
embedding but reuses layer 1's keys and projected values before the layer 1
token embedding is added. Both layers use six 64-wide heads for keys and
values. Let gradients from both layers reach the shared projections.
This removes 768 × 768 multiply-adds per token if the packed projection
actually shrinks. That is about 1.4% of active attention and MLP projection
work, excluding the output head, attention scores and other operations.
The cost of keeping tensors alive and changing FP8 packing could erase the
saving. Losing deep keys may also hurt retrieval. This is the riskiest option.

## Other papers screened

| Paper | Why it ranks lower |
| --- | --- |
| [GatedV](https://arxiv.org/abs/2611.02145) | Applying SiLU to values is a cheap alternative to the learned gate. The largest model was 26M and timing covered only the forward pass. |
| [Invertible Query-Key Coupling](https://arxiv.org/pdf/2604.01683#page=8) | Improved QK-normalized attention at 150M, but the per-head networks added substantial training overhead. |
| [Language Models Can Benefit from Domain-Specific Inductive Biases](https://arxiv.org/pdf/2611.03756#page=14) | The FineWeb experiments used a modified NanoGPT with a separate activation-learning phase and disabled mixed precision. |
| [When Can Attention Heads Be Statically Defined?](https://arxiv.org/abs/2609.34650) | At 124M, replacing 25% of heads halfway through training increased perplexity by 0.77%, equivalent to about 0.0077 loss. Only the later updates accelerated. |

## Second screen (2026-12-27)

Searched for 2026 architecture papers while the value-gate pair runs. Upstream PR titles through
#453 show no match for any of these; diffs were not read. Several numbers below come from
model-extracted summaries of the papers and need checking against the PDFs before a spec.

| Rank | Paper | Idea for #422 | Paper result | Cost | Overlap with #422 |
| --- | --- | --- | --- | --- | --- |
| 1 | [Progressive Residual Warmup](https://arxiv.org/abs/2603.05369) | Scale each layer's branch by min(t/(T·l), 1) early in training; deeper layers switch on later | 130M Llama-style: C4 PPL 14.67 → 14.30 (≈ −0.025 nats), 50B tokens | No parameters; can fold into the existing post-lambdas | None found. Main risk: 1,049 steps need T rescaled (~10 steps), so layer 10 would warm up over ~10% of training |
| 2 | [Chorus](https://arxiv.org/abs/2611.23386) | Feed the gated, projected n-gram vector into V (v ← v + g·P(z)) on value-embedding layers | vs Engram: −0.0097 BPB at 133M, 3 seeds (corrected from the PDF, see review) | One projection per layer, about one extra V projection | #422 has token value embeddings and residual n-gram injection, never n-grams in V. Our table is 1/32 size |
| 3 | [Many Sites, Rich Gates](https://arxiv.org/abs/2612.13575) | Replace the scalar MUDD gate on n-gram injections with a per-channel GELU gate and output projection | −0.067 to −0.107 nats at 299M, but against a model with no n-gram tables | 2–3 768-wide matmuls per site | High: most of its gain is having tables at all, which #422 already does |
| 4 | [Learning Less Is More](https://arxiv.org/abs/2605.10504) | Upper-half Q/K learning rate × 0.25 for the first ~4% of steps | −0.0187 at 270M, but only 0.018 PPL on a Llama-style model | Free (optimizer only) | Gain nearly vanishes on modern architectures |
| 5 | [Symmetry Breaking](https://arxiv.org/abs/2601.22257) | Untrained per-batch random query and value biases | GPT-2 124M: about −0.03 with GELU (summary), large only with PReLU/ECD | Free | QK-norm and Muon untested; weak evidence |
| 6 | [Depth-Attention](https://arxiv.org/abs/2606.05014) | Attention over earlier layers' values | −0.023 at 500M; +9–11% step time unfused | No parameters | High: MUDD (#259) already routes earlier layers into attention values |

Recommendation: progressive residual warmup next (free, untouched upstream), then the Chorus
n-gram value path. Open choices for either go to the user before any build.

## Third screen (2026-12-27)

What Phase 5 has taught us so far: paper gains shrank 3–6x or reversed on #422 (value gate, ProRes,
context demand); one extra elementwise pass over V costs about 0.6% per layer on the port; holding
any part of the model back during the first ~200 peak-LR steps costs loss; on the port 1 mnat is worth
about 0.43% time (step-cut line).

Upstream Track 1 since #422 (PR titles, 2026-12-27): #430 V/O momentum spectrum (27.604 s), #433
(26.968 s), #435 (26.626 s), #436 skip n-gram Adam decay before the first update, #441/#442/#450
CPU packing, int32 row ids, FP8 amax (−398 ms), #454 Schatten-4 polar pre-normalization, #453 stack
of #436 + #442 + #450 + #441 + #454 at 25.922 s (n=16), #456 FP8 MLP epilogue (−0.88 s). The frontier
is about 1.9 s (7%) ahead of our #422 base; an H100 PR from Phase 5 has to land on that chain.

| Candidate | Evidence | Fit for #422 | Verdict |
| --- | --- | --- | --- |
| Start the learned layer scales near their trained values (own idea, from the ProRes result) | None yet; first check how far post/resid lambdas move in a control | Free; acts on the early-step sensitivity | Check the control's lambdas first |
| Schatten-4 polar pre-normalization ([#454](https://github.com/KellerJordan/modded-nanogpt/pull/454)) | 8xH100 on master, n=6: −143 ms, −0.43 mnat at 1,194 steps | #422 already runs 4 maps (master ran 6), so only the −0.43 mnat is left | Too small to measure on the port (~9 pairs); H100 stack item only |
| Centered mask-aware SSMax ([#409](https://github.com/KellerJordan/modded-nanogpt/pull/409)) | 8xH100, n=10 | #414/#422 already have SSMax | Already in the base |
| [Affine-Scaled Attention](https://arxiv.org/abs/2602.23057) | Distillation runs, loss 2.82 vs 2.82 at 0.5B, no seeds or timing | A per-query scale on softmax weights | Weak evidence; skip |
| Learning Less Is More (upper Q/K LR x0.25 early) | Gain nearly vanishes on modern models | Another early hold-back | ProRes predicts harm; skip |
| Value gate on fewer layers | −0.0016 on 7 layers at +4.45% | Needs <= +0.7% time to pay | Low; the gain likely shrinks with the cost |

## Review · Progressive residual warmup (2026-12-27)

**Idea.** [ProRes](https://arxiv.org/abs/2603.05369) (Eq. 2) multiplies each layer's branch output
by a fixed schedule α(l, t) = min(t / (T·l), 1), l = 1..L. Layer 1 switches on first, the deepest
layer last, all are at 1 after T·L steps. Quality idea, no learned parameters.

**Paper evidence.** AdamW, Llama-style Pre-LN, 100k steps, T = 1000 (untuned).
C4 PPL 130M 14.67 → 14.30 (≈ −0.025 nats), 350M 12.36 → 11.74, 1.3B 10.32 → 9.86.
Baselines that already scale depth gain less: LayerNorm Scaling 130M 14.45 → 14.22, Sandwich-LN
14.55 → 14.50. 350M sweep (60k steps): total warmup 1k steps (1.7% of training) already gives
15.21 → 14.60, best 12k–24k (20–40%) at 14.41, 48k worse. Linear beats sqrt, equal and reverse;
reverse and stagewise-from-zero hurt. No Muon, no run under 60k steps, seeds not stated.

**Against #422.**
- No LR warmup: lr_mul starts at 1.0 and cools down over the last 80% of the main stages, so peak
  LR lasts only the first ~200 steps. Muting deep layers then spends the high-LR window.
- Already near identity at init: MLP c_proj starts at zero, and learned resid/post lambdas
  rescale every branch. Attention O is random. Expect the smaller "already scaled" gains.
- Muon/ANVIL and Adam updates are scale-invariant, so a small α slows a layer's forward share, not
  its weight updates. Learned post-lambdas can partly compensate during the ramp.
- Closest local result: progressive MLP width (+8.2 mnat). Early handicaps have hurt in 1,049 steps.

**Cost.** α folds into existing scales: the attention o_gain (0-D), the MLP/MoE fold_p copy at
quantization, and layer 10's MUDD mixes mu[9], mu[13]. No new kernels. Expected time change ≈ 0.
α must be an address-stable buffer updated in place each step (CUDA graphs), like `_ssmax_cap`.

**Loss model.** Central −0.0005, range −0.003 to +0.002. About a 1 in 5 chance of clearing the
−0.002 bar. Being free, any repeatable gain would still pay at 8xH100.

**Rules.** No data, validation or compile-flag change. The schedule depends only on the step.

**Variants.**
| Variant | Total warmup (11 layers) | Note |
| --- | --- | --- |
| A, paper ratio | T = 11, ~121 steps (12%) | The paper's main-run fraction |
| B, short | T = 3, ~33 steps (3%) | Protects the peak-LR window |
| C, long | T = 24, ~264 steps (25%) | The paper's best fraction, ends with stage 1 |
| D, attention only | as A | MLP outputs already start at zero |

**Open choices (to the user before any build):** warmup length (A, B, C or all three as one
batch); layer index (physical depth 1–11 including the empty layers 4, 6, 7, 9, or counting only
layers that have the branch); both branches or attention only; α at step 0 exactly 0 (paper) or
1/(T·l) (avoids all-zero gradients in the first update); layer 10's MUDD-mixed branches and
layer 8's parallel MLP included or not.

**Built 2026-12-27** as a seven-pair grid on [`experiment/prores`](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/prores/docs/prores.md) (user: test as many combinations as useful). Fixed: rank over the 9 non-empty layers, both MUDD-layer branches included, α starts at (t + 1).

**Pre-registration.** Seed 999 pair against fresh `f369135`. Expand to seeds 1000–1003 only if
loss improves by more than 0.002 with no clear slowdown. Kill if loss is worse by more than 0.001.

## Review · Chorus n-gram value path (2026-12-27)

**Idea.** [Chorus](https://arxiv.org/abs/2611.23386) (Chung and Du, v3) builds one shared n-gram
vector z per token and reads it into the attention values of selected layers (Eq. 4):
v ← v + g ⊙ P_l(s ⊙ z), with s = 2σ(A_l·norm(h)) a per-channel gate (d×d), P_l a per-layer d_v×d
projection and g = 2σ(G_l·norm(h)[:32]) a per-head gate. It also injects z once at the input
(Eq. 3). Paper: even layers; tables and gates zero-initialized, so gates start at 1 and the value
path starts at 0. Quality idea; costs matmuls.

**Paper evidence.** Validation BPB, 3 seeds, Muon backbone, 6k–10k updates of 524k targets, no
token value embeddings in any comparison. FineWeb 133M (60M tables): plain 1.0823, Engram 1.0665,
Chorus 1.0568 (−0.0097 vs Engram). 1B (one seed): Engram 0.9368, Chorus 0.9282. The gain over
Engram holds from 20M to 9.6B table parameters. Ablations (ClimbMix 20.7M, one seed): input-only read
+0.0134, no layer-specific projection +0.0070, no channel gate s +0.0026, no conv +0.0014. Cost:
+11.4% MACs at 133M, wall-clock about 1.14x plain (summary numbers, not checked in the PDF).
No short runs, no stacking on value embeddings.

**Against #422.**
- #422 already shares one hashed bigram + trigram table (2.0B parameters on the port, 65B on
  8xH100) and adds it to the residual at layers 0, 1, 4, 5, 9 with per-token MUDD gates. That is
  Engram-like, so the paper's Chorus vs Engram gap is the right anchor, not Chorus vs plain.
- Layer 10 already has a crude value path: its MUDD value mix reads cache[0], the input residual that
  holds the n-gram injection, with per-token gates. The test should target other layers.
- Token value embeddings on layers 1, 2, 8, 10 already give V a gated per-token prior. The paper
  removed these from every comparison.
- Our z is the raw signed bigram + trigram sum, without Chorus's token table U, conv or a gate.
  The paper credits U and the refinements with large parts of its gain.
- Our track record: paper gains shrank 3–6x or reversed (value gate −0.0091 → −0.0016, ProRes
  −0.025 → +0.006).

**Cost.** Per read layer, the faithful form adds two 768×768 matmuls (A_l, P_l) per token, about
1.2M multiply-adds. Four layers is about +5% of the model's matmul work outside the output head,
likely +4–6% time. The value gate's +4.45% for elementwise work alone shows extra passes over V
are not free. An identity read (P = I, no A) adds only an elementwise add into the existing aux_v
path. The n-gram vector is already computed once per token, so no new table reads.

**Price.** The port step-cut line (26 fewer steps: +4.3 mnat for −1.85%) values about 0.43% time per
mnat. At +5% time, faithful Chorus would need about −0.012 to pay; at ≤ +1%, about −0.0023.

**Loss model.** Central −0.0015, range +0.001 to −0.005, for the faithful form on two to four layers.
Identity read: central −0.0005. About a 1 in 6 chance that either clears −0.002 at a price that pays.

**Rules.** No data, validation or compile-flag change. New parameters are trained in the run.
New per-step tensors need address-stable buffers for the CUDA graphs.

**Variants.**
| Variant | Read layers | Projection and gates | Est. time | Note |
| --- | --- | --- | --- | --- |
| A, identity | 2, 8 (value-embedding layers, no MUDD value path) | P = I; per-head gate on [h:6, z:6], like the ve gate | +0–0.5% | Nearly free; z added next to the token value embedding |
| B, projected | 2, 8 | P_l zero-init + per-head gate (no A) | +1.5–2.5% | The paper's main lever (layer-specific projection) |
| C, faithful | 0, 2, 8 (even attention layers except 10) | A_l, P_l, G_l as Eq. 4 | +4–6% | Closest to the paper; likely too slow to pay |
| D, all value layers | 0, 1, 2, 3, 5, 8 | as B | +4–5% | Upper bound on the effect |

Half-width value layers 1 and 8 (v_dim 64 per head, 384 total) need P_l of 384×768 or the first 384
channels of z for A.

**Recommendation.** Run A and B as one batch (two seed-999 pairs, about 1 h). A tells whether
n-grams in V help at all; B whether a learned projection is worth its cost. C and D only if B clears
the bar. Go: loss better than −0.002 at ≤ +1% time (A), or a gain of at least 1 mnat per 0.43% time
(B). Kill: loss worse than +0.001.

**Open choices (to the user before any build):** read layers (2 and 8, or 1, 2, 8, or the paper's
even layers); identity, projection, or both as a batch; the gate (reuse the ve gate inputs, the
paper's 32-channel per-head gate, or none); gate init (paper: z-path starts at 0 through zero-init P;
for A, a gate bias that starts it small); half-width layers 1 and 8 (project to 384 or skip them);
whether to add Chorus's token table U or conv to z (not planned: more parameters and kernels).

**Built 2026-12-27** on [`experiment/chorus`](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/chorus/docs/chorus.md): variants A and B on layers 2 and 8 (user), the value-embedding gate form, layer 8 projected to 384. Own choices: zero init (step 0 = control), Adam settings from `ve_gate_bank` and MUDD.

**Seed 999 result 2026-12-27:** B proj −0.004199 at +2.524% time (best Phase 5 gain, about 3x the central guess above), but it needs ~5.9 mnat at the port price, so it misses its bar. A identity −0.001082 at +3.212%, misses. Identity costs more time than proj, so the fixed read path is the cost to cut. Table in docs/chorus.md on the branch. **Five seeds 2026-12-27 (999–1003):** proj −0.003898 ± 0.000808, lower on 5/5, at +3.896% time: the gain is real, but it pays only if the time cost falls to about +1.7%.

## First paired result · RTX 5090

| Experiment | Fresh #422 port loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| N-gram control, all seven layers, seed 999 | 3.297001 / 700.580 | 3.295659 / 720.221 | −0.001342 | +19.641 s (+2.804%) |

The candidate needed loss below 3.295001 to trigger seeds 1000–1003.
One pair cannot establish a repeatable gain. The [Phase 4](phase4.md)
Canon-B reuse and fusion test also traded lower loss for more time
(−0.001540, +3.485% over two separate pairs). The
[two-layer version](https://github.com/x4ahmed/modded-nanogpt/blob/eb17d1d/docs/context-demand.md)
remains available as an independent comparison.

## Screening protocol

Use fresh matched pairs on the same 5090 allocation, environment, data,
schedule and full validation. At the 0.002 threshold,
even 1% overhead on the published #422 run would cost 278 ms. A quality
gain must pay for its overhead in a shorter matched-loss run. Neither a
single seed nor a projection FLOP count establishes that.

The novelty check covered 346 open and closed upstream PR titles and bodies
through #455, the [record and rules](https://github.com/KellerJordan/modded-nanogpt#rules)
and [local results](https://app.notion.com/p/3b70b758a24e80a48b1ad83a7b776d1b).
No exact match surfaced for these adaptations. The search did not cover
every diff or comment. Keep data streams and compile flags unchanged.
For an eventual 8 × H100 claim, compare on the same hardware, count every
run and meet mean loss ≤ 3.28 at one-sided p < 0.01. Recheck newer work
such as [#453](https://github.com/KellerJordan/modded-nanogpt/pull/453)
before investing in a record submission.
