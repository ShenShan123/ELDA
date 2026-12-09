# Baseline and Control Reproducibility Audit

Audit date: 2026-07-30.

This document records the configurations actually represented by the frozen
artifacts. It deliberately separates the data used to train each checkpoint
from the final development-deduplicated test reference used to compute
reference-dependent metrics.

## 1. Cross-method audit

| Item | Actual status |
|---|---|
| Final corpus split | The final corpus contains 170,940 training, 9,396 validation, and 11,574 test objects. The final reference-dependent evaluation removes 182 training matches and 2 validation-only matches from the test split, yielding 11,390 reference objects. |
| Training data of generic graph baselines | AutoGraph, G2PT, and DiGress were trained on the earlier `CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL` corpus: 173,700 training, 10,054 validation, and 11,681 test graphs. |
| Training data of the selected ELDA checkpoint | The selected checkpoint records 171,192 training, 9,639 validation, and 11,574 test source-clean objects. It was not retrained after the final training/validation filtering to 170,940/9,396. |
| Validation use | AutoGraph and G2PT use validation loss for checkpoint selection. ELDA uses validation loss for checkpoint selection. DiGress additionally uses training+validation node counts to estimate its unconditional node-count prior; node- and edge-type marginals use training data only. |
| Number of generation attempts | Every reported method has 1,024 one-shot generation attempts. These are a common denominator, not paired conditional test examples. The endpoint-complete ELDA/control runs use explicit attempt ordinals 0--1,023. |
| Common seed | No. AutoGraph, G2PT, DiGress, and ELDA were not generated with one common RNG seed. Their samples are independent unconditional draws. |
| Conditioning | No method receives the cell count, graph size, skeleton, statistics, or profile of a test object. AutoGraph, G2PT, and ELDA begin from a start token. DiGress samples node count from a learned training+validation prior. |
| Native-output policy | Baseline-native outputs are evaluated before semantic completion. The deterministic realization/repair adapter is a separate adapted protocol. |
| Code freeze | Checkpoints are hashable and configurations are present, but all three upstream repositories contain local modifications. A clean commit containing the adapters was not made before every run. Reproduction should therefore use the recorded source-file hashes or an archived code snapshot, not the upstream commit alone. |

The current artifacts do **not** support the claim that all methods were
trained on the final 170,940/9,396 split. The defensible wording is:

> All methods are evaluated using 1,024 unconditional one-shot attempts and a
> common development-deduplicated reference of 11,390 test subcircuits.
> Generic graph baselines use the earlier frozen GC_FULL graph corpus, whereas
> ELDA and its decoding controls use the source-clean V6.1 sequence corpus.

If identical training objects are required as an experimental claim, all
generic baselines and the selected ELDA checkpoint must be retrained.

## 2. Shared generic-graph adaptation

The native training view used by AutoGraph, G2PT, and DiGress is not a
cell-only graph. It is the heterogeneous GC_FULL graph with:

- Nangate45 cell nodes carrying their cell-type label;
- one special `NET` node type;
- one special `BOUNDARY_STUB` node type;
- reciprocal edges in the stored PyG graph;
- no generated Liberty load-pin identity, driver endpoint identity,
  source-to-demand assignment, or ELDA source-capacity object.

The graph contains 141 node classes in total. The stored source graphs have
four edge classes after DiGress adds class 0 for no-edge; AutoGraph and G2PT
collapse the observed edge attributes to one generic adjacency relation.
Public common graph metrics later project outputs to the same cell-level graph
view. This evaluation projection must not be confused with the native
baseline training representation.

## 3. AutoGraph

| Field | Frozen setting |
|---|---|
| Baseline | AutoGraph-labeled |
| Code source | `https://github.com/BorgwardtLab/AutoGraph.git` |
| Upstream/base commit | `3dd81701f533781e390919f0858a57dd5e4089ab` |
| Local implementation | Official AutoGraph model/tokenizer with a local GC_FULL data wrapper and labeled-node configuration |
| Input/output representation | Labeled heterogeneous GC_FULL graph serialized by `Graph2TrailTokenizer`; output is an undirected labeled PyG graph |
| Node labels | Original `graph.x` labels retained: Nangate45 cell types plus `NET` and `BOUNDARY_STUB` |
| Edge direction/type | Direction discarded (`undirected=True`); all edge labels collapsed to one generic edge type |
| Serialization order | Randomized reversible graph-trail serialization with `SOS`, reset/adjacency symbols, node/type symbols, and `EOS`; no fixed BFS/DFS order |
| Layers / hidden / heads / FFN | 12 / 768 / 12 / 3,072 |
| Vocabulary / parameters | 5,148 / 121,172,736 |
| Context and output limit | 2,048 tokens; training sequences are truncated to 2,048 |
| Training data | 173,700 train; 10,054 validation |
| Training | 20 epochs; 868,500 micro-batch steps; batch 4; no gradient accumulation; BF16; gradient clipping 1.0 |
| Optimizer | AdamW, learning rate \(4\times10^{-4}\), weight decay 0.01; constant learning rate |
| Checkpoint selection | Minimum validation cross-entropy; selected epoch 20 (zero-based checkpoint field `epoch=19`), validation loss 0.6680516; it coincides with the last epoch |
| Sampling | Start token only; temperature 1.0; top-k 10; maximum length 2,048; stop at EOS or maximum length |
| Size conditioning | None |
| Invalid handling | Decode exception is an invalid attempt; no retry or repair in the native protocol |
| Reconstruction | `Graph2TrailTokenizer.decode`; produces an undirected graph |
| Recorded hardware/time | NVIDIA A100-PCIE-40GB; 101,517.395 s (28.20 h) |
| Reproducibility caveat | The launcher calls `random.seed(4)` but does not explicitly seed NumPy or Torch. The trail tokenizer uses the NumPy global RNG when no RNG is supplied. The run is therefore not fully determined by the recorded seed. |

Checkpoint:

`results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/checkpoints/best.pt`

SHA-256:

`aaf7c44b6941542ed875865431c923b52206bfc0b431264b65c62fa724667ec8`

## 4. G2PT

| Field | Frozen setting |
|---|---|
| Baseline | G2PT-labeled |
| Code source | `https://github.com/tufts-ml/G2PT.git` |
| Upstream/base commit | `e8957613d82ca5fdb916f6d63f76110d9431f5e9` |
| Local modification | Local attributed-graph serializer adds original node-type names; no pin/source/assignment semantics are added |
| Node-set sequence | `<boc>`, then `NODE IDX_i TYPE type_i` records separated by `<sepc>`, followed by `<eoc>` |
| Edge-set sequence | `<bog>`, then `IDX_src IDX_dst EDGE` triples separated by `<sepg>`, followed by `<eog>` |
| Effective node ordering | Original dense PyG node index order. Although the dataset config retains the label `ordering=bfs`, the local adapter emits already serialized strings and does not perform a BFS reorder. |
| Direction | The input string records ordered PyG edge pairs, but the frozen decoder constructs `networkx.Graph`, sorts each endpoint pair, removes self-loops, and deduplicates reciprocal/repeated edges. The evaluated native output is therefore an undirected simple graph. |
| Node labels | Original 141 GC_FULL node classes |
| Model | Decoder-only GPT; 6 layers, hidden size 384, 6 heads, FFN size 1,536, dropout 0, bias disabled |
| Vocabulary / parameters | 614 / 13,452,672 total tensors. The program's “10.86M” message excludes tied/embedding-related tensors and should not be used as the total parameter count. |
| Maximum sequence length | 6,144 tokens |
| Training data | 173,700 train; 10,054 validation |
| Training | 25 epochs; 1,085,625 iterations; batch 4; gradient accumulation 1; BF16; gradient clipping 1.0 |
| Optimizer/schedule | AdamW, learning rate \(10^{-4}\), weight decay 0.1, betas (0.9, 0.95); 1,000-step linear warmup, cosine decay to \(10^{-5}\) |
| Checkpoint selection | Best validation loss: iteration 735,000, validation loss 0.1591 |
| Sampling | Seed 1337; batch 16; temperature 1.0; `do_sample=True`; maximum 6,144; `<eog>` EOS |
| Top-k/top-p | Not explicitly passed. Under the run-time Hugging Face generation defaults this corresponds to top-k 50 and top-p 1.0. |
| Size conditioning | None; prefix is `<boc>` only |
| Pointer/edge handling | Edge triples referring to undeclared nodes are dropped when declarations exist; self-loops and duplicate/reverse edges are discarded |
| Invalid handling | An output is accepted by the native decoder if the decoded graph has at least one edge. Empty/failed decodes are invalid; no connectivity repair or retry |

Checkpoint:

`results/g2pt/phase6_full_labeled_e25_v2/checkpoints/ckpt_best.pt`

SHA-256:

`6efb01d0c7c91de8ce50031d15b20956e0a351df45b19795d5328c555e384bb4`

The training duration and exact physical GPU model were not frozen in a
dedicated run manifest and should not be invented from partial logs.

## 5. DiGress

| Field | Frozen setting |
|---|---|
| Baseline | DiGress-full |
| Code source | `https://github.com/cvignac/DiGress.git` |
| Upstream/base commit | `780242b8d3e7d78316bb5cf90c639fb0cd4c6079` |
| Local implementation | Official discrete diffusion model with a local GC_FULL dataset adapter and output exporter |
| Graph representation | Dense padded graph with 141 node classes and 5 edge classes, where class 0 is no-edge and the four observed edge classes occupy 1--4 |
| Direction | DiGress requires a symmetric edge tensor and samples symmetric adjacency. The stored GC_FULL input contains reciprocal edges; direction is therefore not modeled. |
| Maximum nodes | 512 |
| Node-count prior | Empirical distribution estimated from training+validation node counts; no test-object size is supplied |
| Node/edge marginals | Estimated from training data only |
| Noise process | Discrete marginal transition with cosine schedule |
| Diffusion/sampling steps | 50 reverse diffusion steps |
| Network | 2 graph-transformer layers; node hidden 64, edge hidden 32, global hidden 32; 4 attention heads; FFN dimensions 64/32/32 |
| Parameters | 413,285 |
| Training data | 173,700 train; 10,054 validation |
| Training | 20 epochs; batch 1; workers 0; no gradient clipping; EMA disabled |
| Optimizer | AdamW, learning rate \(2\times10^{-4}\), weight decay \(10^{-12}\) |
| Validation checkpoint rule | Top five by `val/epoch_NLL`; best observed checkpoint is epoch 12 with validation NLL 7558.6021 |
| Native Table-1 sampling checkpoint | The current `phase9_full_optional_e20/decoded_graphs` artifacts were emitted by the in-memory final epoch-20 model because `trainer.test(model)` was called without `ckpt_path="best"` |
| Adapted repair/assembly checkpoint | Existing epoch-12 adapted artifacts use the best-validation checkpoint |
| Sampling seed | Configuration contains seed 0, but the local training entry point does not call `seed_everything` or an equivalent explicit RNG initializer. Full deterministic seeding is not established. |
| Padding/postprocessing | Node mask removes padding nodes; diagonal/self-loops are suppressed; no connectivity repair is applied |
| Size conditioning | No test target; sample size is drawn from the learned training+validation prior |
| Environment | Python 3.9.23, Torch 2.0.1+cu118, PyTorch Lightning 2.0.4; CUDA validation was performed on an NVIDIA A100-PCIE-40GB |

Best-validation checkpoint:

`results/digress/phase9_full_optional_e20/logs/hydra_full_optional_e20/checkpoints/phase9_digress_full_optional_e20/epoch=12.ckpt`

SHA-256:

`2adb8d57a229b9ae23bae33add7f3c1975962c2c5fbd4e0b00992d7815909c4c`

Final epoch checkpoint:

`results/digress/phase9_full_optional_e20/logs/hydra_full_optional_e20/checkpoints/phase9_digress_full_optional_e20/last-v1.ckpt`

SHA-256:

`b2a84a1e67c4e79e7f74cecec3c0b5f979466c8aa2b928cd986484e97283cfe7`

This checkpoint mismatch must be resolved before claiming one common DiGress
checkpoint across the native and adapted tables. Either regenerate native
outputs from epoch 12 or regenerate repair/assembly outputs from the final
epoch-20 checkpoint.

## 6. ELDA model and common endpoint-complete controls

The full ELDA run, unconstrained LM, syntax-only LM, and field-frequency
sampler all use the V6.1 endpoint-complete serializer
`source_net_v6_1_clean_compact_load_v1`.

### Selected checkpoint

| Field | Setting |
|---|---|
| Architecture | Llama-style decoder; 12 layers; hidden 768; 12 heads; FFN 3,072 |
| Vocabulary / parameters | 32,994 / 163,944,192 |
| Maximum position length | 24,576 |
| Initialization/training | Four scratch epochs followed by a lower-learning-rate continuation; the selected checkpoint is continuation epoch 3, i.e. seven cumulative epochs |
| Scratch optimizer | AdamW, learning rate \(6\times10^{-4}\), weight decay 0.1, betas (0.9, 0.95) |
| Continuation optimizer | AdamW, learning rate \(6\times10^{-5}\), weight decay 0.1, betas (0.9, 0.95) |
| Schedule | 1% linear warmup, cosine decay, minimum factor 0.1 |
| Batch | Micro-batch 1; gradient accumulation 8; BF16; gradient clipping 1.0 |
| Long-sequence memory policy | Adaptive gradient checkpointing for sequences of at least 16,384 tokens |
| Checkpoint selection | Minimum validation loss; selected cumulative epoch 7, validation loss 0.0303 |
| Training split recorded by checkpoint | 171,192 / 9,639 / 11,574 |
| Training seed | 0 |

Checkpoint:

`/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt`

SHA-256:

`70fe9eab6885839a4179b45d5438b24af9a80e7e485883bf55f6b247909e7596`

### Common generation settings

- attempts: 0--1,023, one shot each;
- per-attempt seed: 20260629 plus attempt ordinal;
- temperature: 1.0;
- top-k: 20 for LM-based variants;
- maximum length: 24,576;
- no test profile, target cell count, partition skeleton, retry, or repair.

The three controls are decoding-policy controls over the same trained
checkpoint. They are not independently trained models.

## 7. Endpoint-complete controls

### Unconstrained LM

| Field | Setting |
|---|---|
| Representation/tokenizer | Same V6.1 endpoint-complete sequence and tokenizer as ELDA |
| Checkpoint | Same selected ELDA checkpoint |
| Sampling | Seed 20260629 + attempt; top-k 20; temperature 1.0; max length 24,576 |
| Masks | No grammar or semantic logits mask |
| Postprocessing | Parse and validate after generation only; no repair/retry |
| Failure | Token parse failure, incomplete/inconsistent object, strict validation failure, or maximum-length termination |

This is not an independently trained LM. It isolates constrained decoding by
using identical learned logits and disabling the mask at inference.

### Syntax-only LM

The syntax-only grammar retains:

- section order and section delimiters;
- record and field order;
- legal token class for the current field;
- declared pointer token/range filtering (`pointer_mask`);
- cell/pin field vocabulary and pin compatibility enforced by the basic
  record grammar.

It disables:

- Gale--Ryser/residual feasibility;
- same-cell matching exclusion;
- source budget/quota masking;
- demand exactly-once masking;
- output-source coverage;
- self-drive and incremental combinational-cycle masks;
- completion-gated EOS.

EOS is therefore legal after syntactic closure; it does not require semantic
object completion.

Sampling otherwise matches full ELDA: the same checkpoint, attempts, seeds,
top-k 20, temperature 1.0, and maximum length 24,576.

### Constraint-only field-frequency sampler

| Field | Setting |
|---|---|
| LM logits | Not used |
| Frequency source | First 20,000 objects in `train_source_clean.txt` |
| Estimator | Token counts conditioned on the grammar state's current expected field (`state["expect"]`) |
| Backoff | Global training-token frequency, then weight 1 for unseen legal tokens |
| Sampling | Python `random.Random(20260629 + attempt)` over the currently legal token set |
| Grammar | Full `v61_d0_topology_safe` grammar |
| Maximum length | 24,576 |
| Size/termination model | No explicit global size or section-length model beyond field-conditioned token frequencies and grammar legality |

The frozen run has 944/1,024 token-decodable objects and 80 token-decode
failures. Sixty-six attempts are explicitly recorded as reaching maximum
length without EOS. The remaining failures should not all be described as
maximum-length failures without a separate per-attempt audit.

## 8. Decoder-mask table

Legend: `on` means the inference-time policy enforces the item; `off` means it
does not; `syntax` means EOS/closure is checked syntactically but not for
semantic completion.

| Method | Grammar | Typed references | Liberty pin legality | Exact demand coverage | Source quota | Residual feasibility | Same-cell matching prior | Topology safety | Completion EOS gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unconstrained LM | off | off | off | off | off | off | off | off | off |
| Syntax-only LM | on | on | on | off | off | off | off | off | syntax |
| Field-frequency sampler | on | on | on | on | on | on | on | on | on |
| ELDA | on | on | on | on | on | on | on | on | on |

“Same-cell matching prior” is a dataset-structural prior rather than a general
Verilog legality condition and should not be included in the definition of
tool-level netlist validity.

## 9. Freeze status and required cleanup

The following are already frozen:

- checkpoint files and their SHA-256 hashes;
- ELDA Hydra configuration and training-input hashes;
- AutoGraph training/generation summaries;
- G2PT checkpoint iteration, validation loss, generation seed, and decoder;
- DiGress Hydra configuration and checkpoint files;
- ELDA/control run configurations and attempt ordinals.

The following are not yet publication-clean:

1. Generic graph baselines and ELDA were not trained on one identical final
   split.
2. DiGress native and adapted tables currently use different checkpoints.
3. AutoGraph and DiGress lack complete explicit RNG seeding.
4. The repositories are dirty; upstream commit hashes alone do not identify
   the local adapters.
5. G2PT and DiGress training wall-clock time and the G2PT physical GPU model
   were not recorded in a dedicated immutable manifest.

For a reproducible release, archive the exact source tree and record SHA-256
for every local adapter, configuration, mapping, split file, tokenizer, and
checkpoint. Do not rewrite the historical runs as if these missing controls
had already been present.

## 10. Publication seed and infrastructure tables

### Random seeds

| Method/run | Training seed actually initialized | Generation seed actually initialized |
|---|---|---|
| AutoGraph | Python `random=4`; NumPy and Torch not explicitly seeded | No independent reset; inherited RNG state |
| G2PT | Torch 1337 | Torch CPU/CUDA 1337 |
| DiGress | Not established; `seed: 0` is present only as configuration data | Not established |
| ELDA | Lightning seed 0 with worker seeding | `20260629 + attempt_index` |
| Unconstrained/syntax-only ELDA | Same trained ELDA checkpoint | `20260629 + attempt_index` |
| Field-frequency sampler | Not applicable | Python `Random(20260629 + attempt_index)` |
| Representation ablations R1--R4 | Independent Lightning-seeded scratch runs, seed 0 | `20260629 + attempt_index` |
| Decoder ablations | Same trained ELDA checkpoint | `20260629 + attempt_index` |

### Host and tools

| Item | Recorded value |
|---|---|
| GPUs | 4 x NVIDIA A100-PCIE-40GB (40,960 MiB) and 1 x NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB) |
| CPU / memory | 2 x Intel Xeon Platinum 8368Q; 76 physical/152 logical cores; 1,007.5 GiB RAM |
| OS / driver | Ubuntu 22.04.5 LTS; Linux 6.8.0-107-generic; NVIDIA 575.57.08 |
| ELDA run environment | Python 3.11.14; Torch 2.7.0+cu128; Lightning 2.6.0; CUDA 12.8 |
| G2PT archived environment | Python 3.10.20; Torch 2.11.0+cu128; CUDA 12.8 |
| DiGress recorded environment | Python 3.9.23; Torch 2.0.1+cu118; Lightning 2.0.4 |
| Yosys / ABC | Yosys 0.51+101 (`314842d2a`); ABC 1.01 (2025-03-29 build) |
| OpenROAD | v2.0-17598-ga008522d8 |
| KaHyPar | checkout `d207276070d176097273f7d4ee94043067eb97f0`; binary SHA-256 `5faf218ce4cfecd15097a14b73dfe064c46bc74a6dd7536f9cb4ae237739f248` |

All neural jobs use one GPU per process. AutoGraph explicitly records an
A100-PCIE-40GB. The selected ELDA and representation-ablation launch records
use physical GPU 1. G2PT does not have an immutable physical-GPU record, and
the DiGress artifact records A100 environment validation but not an immutable
training-device manifest.

### Representation-ablation training

R1--R4 are four independent scratch-trained models. They share seed 0, four
epochs, global step 85,596, micro-batch 1, gradient accumulation 8, BF16,
context 24,576, no truncation, workers 0, gradient clipping 1.0, AdamW
\((\mathrm{lr}=6\times10^{-4},\ \beta=(0.9,0.95),\
\mathrm{weight\ decay}=0.1)\), cosine scheduling with 855.96 warmup and
77,036.4 schedule steps, and adaptive checkpointing at 16,384 tokens. The
validated epoch-4 losses are 0.0615916 (R1), 0.0383801 (R2), 0.0383657 (R3),
and 0.0390357 (R4).
