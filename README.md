# MiniPLE: small language models, measurable improvements

Build and test an improvement to a **146,496,016-parameter language model** on **one NVIDIA RTX 3090 (24 GB)**. Choose one main track, state a hypothesis, run controlled experiments, and explain what the evidence supports. A well-explained negative result is a valid research outcome.

**3B and 50B refer to training tokens, not model parameters.** Both supplied checkpoints have the same 146.5M-parameter architecture. The default command trains a new model from random initialization for approximately 3B tokens. It does not load either supplied checkpoint.

## This submission: Track F, Italian continued pretraining

This branch (`track-f`) adds a Track F experiment. The supplied **50B English checkpoint** is adapted to Italian by continued pretraining: a new training stage with a fresh optimizer and schedule, not a scratch run. The experiment measures how much Italian the model gains from about 1B tokens, how much English it forgets, and how **20% English replay** and a **4× lower peak learning rate** change that trade-off.

| Model | Change from base | Italian test CE ↓ | Italian test bits/byte ↓ | English L2 CE ↓ (frozen protocol) |
|---|---|---:|---:|---:|
| Base 50B | none | 4.2225 | 2.2093 | 2.7997 |
| A | Italian only, 1× LR | **1.9420** | **1.0161** | 4.4080 |
| B | 20% English replay, 1× LR | 1.9738 | 1.0327 | 3.1541 |
| C | 20% replay, 0.25× LR | 2.0216 | 1.0578 | **2.9836** |
| C2 | C with a different Italian document order (replicate) | 2.0213 | 1.0576 | 2.9851 |
| D | Italian only, 0.25× LR | 1.9816 | 1.0368 | 3.9313 |

Every arm trains on 999,915,520 tokens (6,103 updates of 163,840) from the same base checkpoint, which inherits 49,999,872,000 pretraining tokens. The Italian data are FineWeb-2 `ita_Latn` with pinned revision, document-disjoint train/dev/test, and benchmark-contaminated documents removed. The frozen course tokenizer is unchanged.

**Main findings** (preliminary: one run per arm plus one replicate):
- Replay protects English far more cheaply than a lower LR. It recovers about 24–47 nats of English CE per nat of Italian CE given up, against 3.5–13 for the lower LR.
- Italian grammar improves strongly (MultiBLiMP-ita 0.56 → 0.94).
- Knowledge-heavy Italian tasks barely move, and Evalita-LLM multiple choice shows no gain.
- Runs used an **RTX 3060 12 GB under WSL2**, not the protocol's 3090: about 75 GPU-hours in total, including pilots and evaluations.

**Where to look:**

| File | Contents |
|---|---|
| [`reports/track_f/latex_report/`](reports/track_f/latex_report/) | Submission report (2-page LaTeX, course template): approaches, failures and fixes, numeric results; [`track_f_report_latex.zip`](reports/track_f/track_f_report_latex.zip) uploads directly to Overleaf; [`track_f_report_preview.pdf`](reports/track_f/track_f_report_preview.pdf) is a preview build |
| [`reports/track_f/REPORT.md`](reports/track_f/REPORT.md) | Detailed technical report: method, reproduction, all results, interpretation, costs, limitations, artifact hashes |
| [`reports/track_f/result.json`](reports/track_f/result.json) | Machine-readable result metadata (`templates/result.json` schema, one entry per arm) |
| [`reports/track_f/PROPOSAL.md`](reports/track_f/PROPOSAL.md) | Proposal, plan changes and the experiment ledger, including failed attempts |
| [`reports/track_f/OVERVIEW.md`](reports/track_f/OVERVIEW.md) | Concept overview of the design and timeline (no results) |
| [`reports/track_f/results_final.md`](reports/track_f/results_final.md) | All held-out losses and benchmark scores, dev and test |
| [`reports/track_f/analysis_final.md`](reports/track_f/analysis_final.md) | Paired differences, pre-registered rules, replicate check, replay-vs-LR cost ratios |
| [`reports/track_f/samples_dev_final.md`](reports/track_f/samples_dev_final.md) | Fixed-prompt Italian and English samples from every model |
| [`reports/track_f/adaptation_final.png`](reports/track_f/adaptation_final.png) | Training CE, Italian dev CE and English CE against adaptation tokens |
| [`docs/TRACK_F_ITALIAN.md`](docs/TRACK_F_ITALIAN.md) | Pipeline documentation: data, adaptation, benchmarks, measured probes and pilots |

**Reproduce** (after the setup in [First commands](#first-commands), with the 50B checkpoint installed and verified). The full sequence, with every flag and the evaluation and analysis steps, is in [REPORT.md §3](reports/track_f/REPORT.md#3-reproduction).

```bash
python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b
python split_italian.py --out-dir data/italian_raw_v1 --max-docs 1000000
python scripts/check_contamination.py --split-dir data/italian_raw_v1 --split train \
    --out reports/track_f/contamination_italian_v1.json
python prepare_italian.py --split-dir data/italian_raw_v1 --out-dir data/italian_v1 \
    --exclude-ids reports/track_f/contamination_italian_v1.json
DATA_DIR=data/italian_v1 bash scripts/run_lr_pilots.sh     # three short LR pilots
DATA_DIR=data/italian_v1 bash scripts/run_main_arms.sh     # applies the LR rule, then arms A and B
DATA_DIR=data/italian_v1 bash scripts/run_arm_c.sh
DATA_DIR=data/italian_v1 bash scripts/run_arm_d.sh
python scripts/permute_italian_train.py --source-dir data/italian_v1 \
    --out-dir data/italian_v1_order1338 --seed 1338
DATA_DIR=data/italian_v1_order1338 OUT_DIR=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338 \
    bash scripts/run_arm_c.sh                               # replicate C2
CHECKPOINT=<final_italian.pt> OUT_DIR=<run>/eval SPLITS=dev bash scripts/eval_track_f.sh   # each model
bash scripts/run_final_evals.sh                            # paired losses, samples, Italian test split
```

The English replay arms (B, C, C2) also need the prepared 3B corpus (`python scripts/download_data.py`). Each 1B-token arm took 12.7–14.7 GPU-hours on the 3060.

**Track F code** (all new files; no course file was modified):

| File | Purpose |
|---|---|
| `split_italian.py` | Samples the pinned FineWeb-2 Italian source and builds the document-disjoint train/dev/test split |
| `prepare_italian.py`, `italian_data.py` | Tokenizes with the frozen tokenizer, packs BOS-delimited documents, records tokenizer statistics and hashes |
| `adapt_italian.py`, `scripts/adapt_italian.sh` | Continued-pretraining stage from the 50B checkpoint, with optional English replay (`REPLAY_PATTERN`), resume and lineage checks |
| `scripts/run_lr_pilots.sh`, `scripts/run_main_arms.sh`, `scripts/run_arm_c.sh`, `scripts/run_arm_d.sh` | Launchers for the pilots and arms A–D (and C2) |
| `scripts/check_contamination.py` | N-gram scan of the Italian training split against the Italian benchmark items |
| `scripts/permute_italian_train.py` | Builds the data-order replicate corpus (whole documents permuted; dev/test unchanged) |
| `scripts/evaluate_italian_loss.py`, `scripts/evaluate_italian.py`, `scripts/eval_track_f.sh` | Italian held-out loss and bits/byte, Italian benchmarks and Evalita at pinned dataset revisions, full evaluation of one checkpoint |
| `scripts/paired_loss_noise.py`, `scripts/sample_italian.py`, `scripts/run_final_evals.sh` | Per-sequence paired losses, fixed-prompt samples, the final dev and test evaluation |
| `scripts/summarize_track_f.py`, `scripts/analyze_track_f.py`, `scripts/plot_adaptation.py` | Result tables, pre-registered rules and noise analysis, training curves |
| `tests/test_italian_pipeline.py` | CPU checks: split disjointness, packing, bits/byte, resume, replay accounting, contamination, permutation, analysis |

**Not in Git:** `data/` and `runs/` are ignored by `.gitignore`. Checkpoints (about 1.41 GB each) go to the course artifact storage; their SHA256 values are listed in the report.

## Source, prepared data, and optional checkpoints

Get the source from the public [spindro/miniple-challenge repository](https://github.com/spindro/miniple-challenge) and the optional checkpoints from [release v1.1.0](https://github.com/spindro/miniple-challenge/releases/tag/v1.1.0). The source checkout includes code, documents, assignment and historical results, and the **frozen validation file and tokenizer**. The two full training checkpoints are separate release assets. **Scratch training needs neither checkpoint.** Download the prepared **3B training data** as three separate assets from [data release `data-3b-v1`](https://github.com/spindro/miniple-challenge/releases/tag/data-3b-v1). Training data is kept out of Git. See [downloads and attribution](docs/DISTRIBUTION.md).

Start with the **current main branch** and follow [the installation guide](docs/SETUP.md): create the environment, verify the bundled references, download and validate the prepared 3B data, then launch your candidate experiment. Source tag `v1.1.0` predates the data downloader; the checkpoint release remains `v1.1.0`. The supplied requirements include the verified data-preparation dependency, `datasets==5.0.1`.

Follow [the download and distribution guide](docs/DISTRIBUTION.md). No GitHub account or invitation is required to download the public assignment. Download only what your experiment uses:

```bash
# Reference evaluation: download only the 3B-token checkpoint.
python3 scripts/download_checkpoints.py --checkpoint 3b
python3 scripts/verify_artifacts.py --checkpoints 3b

# E/F adaptation: use --checkpoint 50b and verify --checkpoints 50b instead.
```

The downloader reads its repository and release tag from `distribution.json` and verifies each checkpoint against the supplied SHA256 manifest before installing it.

## Choose a track

| Track | Main question | Starting point | Primary result |
|---|---|---|---|
| A — Quality at equal tokens | Can you learn a better model from the same token budget? | Random initialization | Lower fixed held-out next-token loss at 2,999,910,400 tokens |
| B — Token efficiency | Can you reach the baseline quality with fewer tokens? | Random initialization | Fewer tokens to validation loss ≤ 3.0082439556717873 |
| C — Training speed | Can you reach that quality sooner on one 3090? | Random initialization | Less elapsed training time to the same target |
| D — Data mixtures | Can better data selection or ordering improve learning? | Random initialization | A declared A, B, or C objective, with the model recipe controlled |
| E — Instruction tuning | Can you turn the 50B base model into a useful instruction follower? | Supplied 50B checkpoint | Held-out instruction-following quality and retained base capabilities |
| F — Italian | Can you produce a useful Italian model? | 50B checkpoint for adaptation, or a separately reported 3B scratch run | Italian quality, token efficiency, and English retention |

Architecture, optimizer, and systems ideas include MoEs, n-gram features, learning-rate or optimizer changes, training-speedrun techniques, and multi-token prediction. These are options, not a required checklist. See [the complete track briefs](docs/TRACKS.md).

## Start here

1. Read [setup and commands](docs/SETUP.md), then inspect [the baseline](docs/BASELINE.md).
2. Read [comparison rules](docs/PROTOCOL.md) before choosing your metric.
3. Study [how the code works](docs/CODE_GUIDE.md) and the [reading guide](docs/READING.md).
4. Fill in [your experiment proposal](templates/PROPOSAL.md) and make one small, testable change.
5. Submit the [report](templates/REPORT.md), raw results, code, and model artifacts described in [deliverables](docs/DELIVERABLES.md).

Agents working in this folder should read [AGENTS.md](AGENTS.md). Course staff should read [INSTRUCTOR.md](docs/INSTRUCTOR.md).

The [classroom presentation](presentation/README.md) includes an editable PowerPoint with speaker notes and a PDF copy.

## First commands

On the allocated Linux machine, clone the assignment and prepare the environment and data:

```bash
git clone https://github.com/spindro/miniple-challenge.git
cd miniple-challenge
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

After preparation and parity checks, make and record your experimental change before launching your candidate on an allocated GPU. Reproducing the unchanged baseline is optional when the supplied control meets your track's parity conditions:

```bash
GPU_ID=0 OUT_DIR=runs/my_candidate_3b bash scripts/train.sh
```

The prepared corpus is about **6.02 GB**, split into three roughly **2.01 GB** downloads. Allow about **12 GB free** during download/extraction, plus environment and checkpoint space; installed data uses about 6 GB. Reconstruction from pinned upstream sources remains an [alternative](docs/SETUP.md#alternative-reconstruct-from-upstream-sources). For A/B, you may use the supplied assignment baseline as the unchanged control without retraining it after all four full training-stream SHA256s match its canonical data manifest. Keep the frozen tokenizer/validation, source order, mixture, token accounting and seed 1337 fixed, and disclose software and numerical differences. Otherwise run an unchanged control on your corpus. For C, use the supplied timing only when the documented hardware, software, cache state, timer boundaries and comparison endpoint match; otherwise run a matched reference. The supplied complete-run endpoint is not a verified earliest saved time-to-target. For D, the supplied default-data run may be the control arm when other conditions match; otherwise run a control that isolates the intentional data change. See [the baseline](docs/BASELINE.md) and [setup](docs/SETUP.md).

## Supplied reference results

| Reference | Parameters | Predicted training tokens | Fixed L2 validation CE ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| Assignment 3B | 146,496,016 | 2,999,910,400 | 3.008244 | 20.251806 |
| 50B | 146,496,016 | 49,999,872,000 | 2.799718 | 16.440013 |

![Assignment 3B training and validation curves](baselines/3b/losses.png)

The training plot includes sampled-softmax objectives with different candidate counts. Their losses are diagnostic curves; **the common comparison metric is full-vocabulary next-token cross-entropy on the frozen validation set**. Auxiliary MTP or MoE losses must be reported separately.

## Folder contents

```text
AGENTS.md                 Instructions for coding agents
docs/                     Track briefs, protocol, setup, background, readings
templates/                Proposal, report, and machine-readable result template
model.py, train.py, ...   Editable training implementation
scripts/                  Install, train, check, evaluate, generate
distribution.json         Repository and release used by the checkpoint downloader
data_distribution.json    Separate prepared-data release and integrity manifest
tests/                    CPU checks for loss, data, and artifact integrity
data/ultrafineweb_3b/      Downloaded prepared 3B corpus; excluded from Git
baselines/3b/             Assignment control, canonical data hashes, optional checkpoint
baselines/historical_3b_20261022/  Archived original 3B evidence
baselines/50b/            Original results/provenance; optional downloaded checkpoint
baselines/validation/     Frozen validation set and tokenizer, included in Git
runs/                     Your experiments; create a fresh directory for each run

Track F additions (this branch):
split_italian.py, prepare_italian.py, italian_data.py, adapt_italian.py
                          Italian corpus pipeline and continued-pretraining stage
scripts/*italian*, scripts/run_*.sh, scripts/*track_f*, ...
                          Launchers, evaluation, analysis and plotting for Track F
tests/test_italian_pipeline.py  CPU checks for the Italian pipeline
docs/TRACK_F_ITALIAN.md   Track F pipeline documentation
reports/track_f/          Report, ledger, result.json, tables, analysis, samples, plots
data/italian_raw_v1/, data/italian_v1/, data/italian_v1_order1338/
                          Italian corpus (raw split, tokenized, replicate order); excluded from Git
```

The default size band is **131,846,415–161,145,617 total parameters** (±10%). Every stored expert and learned lookup entry counts. See the protocol for tied weights, auxiliary heads, and adaptation tracks. Dates, team size, and the available GPU-hour budget are supplied by the instructor; no deadline or allocation is implied by these files.

The supplied A/B control need not be retrained when the documented parity conditions hold. The classroom slides retain historical reference figures; this README and the protocol define the current target.
