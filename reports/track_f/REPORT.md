# Teaching the 50B MiniPLE model Italian: adaptation gain versus English forgetting, with replay and learning-rate controls (Track F)

- **Track:** F — Italian model, **continued pretraining** (adaptation) of the supplied 50B English base model. This is not a scratch run and no instruction tuning was done.
- **Author(s):** TBD
- **Status:** all runs and evaluations complete (2026-12-10). One run per arm plus one data-order replicate of arm C. English results are on the public development set; Italian results are on our own document-disjoint dev and test splits.
- **Experiment ledger and plan changes:** [`PROPOSAL.md`](PROPOSAL.md). **Concept overview:** [`OVERVIEW.md`](OVERVIEW.md). **Pipeline documentation:** [`docs/TRACK_F_ITALIAN.md`](../../docs/TRACK_F_ITALIAN.md).

## 1. Question and claim

**Question.** How much Italian does the 146.5M-parameter MiniPLE model (pretrained on 50B English tokens) learn from a bounded budget of about 1B tokens of continued pretraining? How much English does it lose? How do 20% English replay and a 4× lower peak learning rate (LR) change that trade-off?

**Starting condition.** Every arm starts from `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…7898`, 49,999,872,000 inherited pretraining tokens). Each run uses a fresh optimizer, LR schedule and data loader, and keeps the frozen course tokenizer and architecture unchanged. Total sample efficiency is therefore not comparable with scratch models.

**Design: a 2×2 grid plus one replicate.** Each arm consumes 999,915,520 tokens (6,103 updates of 163,840 tokens).

| Arm | English replay | Peak LR (Muon / AdamW) | Added |
|---|---|---|---|
| A | none (Italian only) | 1× (8e-4 / 6e-4), chosen by a pre-declared pilot rule | before training |
| B | 20% (`IIIIE`) | 1× | before training |
| C | 20% | 0.25× (2e-4 / 1.5e-4) | after the A/B dev curves; follow-up |
| D | none | 0.25× | after A–C, to complete the 2×2; hypotheses pre-registered before any D result |
| C2 | as C | as C | replicate of C with the Italian training documents in a different order |

**Claims.** All are preliminary: one run per arm. The noise estimate between runs comes from the single C/C2 pair.

1. **Italian adaptation works and is large.** Italian test cross-entropy (CE) falls from **4.2225 to 1.9420** nats/token (bits per byte 2.209 → 1.016) for the Italian-only arm. All five adapted models are 2.20–2.28 nats better than the base model. The grammar benchmark MultiBLiMP-ita rises from 0.561 to 0.933–0.944 in every arm. **The pre-registered success criterion (Italian test CE below the base model's) is met by every arm.**
2. **Unmitigated adaptation causes severe English forgetting.** Frozen English L2 CE rises from 2.7997 to **4.4080** (+1.61 nats). English benchmarks fall toward chance; for example, ARC-Easy `acc` drops from 0.585 to 0.321.
3. **20% replay removes most of that forgetting for a small Italian cost.** English CE is 3.1541 (−1.2545 ± 0.0194 vs A), and Italian test CE rises by 0.0317 ± 0.0016. **The pre-registered replay rule is met:** the English increase falls by far more than the Italian CE rises.
4. **Lowering the LR also protects English, but much less efficiently than replay.**
   - Combined with replay (C), the lower LR brings English CE to 2.9836 (−0.1700 ± 0.0045 vs B) at +0.0480 ± 0.0009 Italian test CE.
   - Without replay (D), it reduces English CE by 0.4768 ± 0.0088 vs A at +0.0396 ± 0.0011 Italian test CE.
   - Per nat of Italian test CE given up, replay recovers **39.6** (A→B) or **23.6** (D→C) nats of English CE. The lower LR recovers **12.0** (A→D) or **3.5** (B→C).
   - The lower LR's effect on English depends on replay. The interaction (D−A)−(C−B) is −0.3068 ± 0.0086 nats on English and −0.0085 ± 0.0008 on Italian test CE.
5. **Beyond grammar and fluency, Italian task gains are small or absent.**
   - LAMBADA-it accuracy rises from 0.075 to 0.17, XCOPA-it from 0.494 to 0.53–0.56, and HellaSwag-it `acc_norm` from 0.290 to 0.31.
   - ARC-it stays at chance.
   - The Evalita-LLM multiple-choice average does not improve (base 0.316, adapted 0.294–0.303).
   - The model writes fluent Italian but states wrong facts (§5.6).
6. **Run-to-run variation is small compared with the effects.** Changing only the Italian document order (C2) moves Italian test CE by −0.0004 ± 0.0005 and English CE by +0.0014 ± 0.0008.
   - Every pre-registered difference between arms passes the pre-registered 3 SD rule.
   - From one pair, the SD is uncertain: its 95% upper bound is 32× the estimate.
   - At that worst case the English conclusions still hold. The 0.03–0.05-nat Italian costs hold on test but not on dev.

**The protocol's CE target does not apply to this track.** The common target 3.0082 is for the English 3B scratch tracks. It is shown here only as context: C and C2 keep English L2 CE below it (2.9836 and 2.9851), B does not (3.1541).

## 2. Method

### 2.1 Why this might work and what is changed

The 50B model already handles Latin-script text with a byte-level tokenizer, so Italian continued pretraining should lower Italian loss quickly. Re-warming the LR on a new distribution is known to raise the loss on the old one, and re-decaying recovers part of it:
- Gupta et al. (2023) report that "rewarming models first increases the loss on upstream and downstream data", and that "smaller learning rates preserve more performance on the upstream dataset".
- Ibrahim et al. (2024) report that "even small amounts of replay are good at mitigating forgetting" (their main runs used 5% replay for SlimPajama and 25% for German), and that "decreasing the schedule's maximum learning rate can help reduce forgetting, whereas increasing it can improve adaptation".

Both papers study larger models and other data, so here they are hypotheses to test, not established facts. We measure both levers, replay and peak LR, at equal total tokens on a 146.5M model and an English-trained tokenizer.

**Nothing in the model changes.** The changes are:
- a new training stage (`adapt_italian.py`) that loads only the base weights;
- an Italian corpus pipeline;
- a deterministic per-microbatch replay mixture;
- evaluation code for Italian held-out loss and Italian benchmarks.

### 2.2 Controls and held-fixed variables

- **Control:** the unmodified 50B checkpoint, evaluated with the same evaluators. Every run also re-evaluates it at update 0. All arms match there: Italian dev-prefix CE 4.2380 and English L2 CE 2.7997.
- **Held fixed across A–D:**
  - base weights, tokenizer, architecture, Italian data and its order;
  - English replay stream, seed 1337, geometry 4×20×2048 (163,840 tokens per update), token budget, schedule shape;
  - precision (bf16 autocast), evaluation sets and evaluators.
- **What differs between arms:** only the replay pattern (A vs B, D vs C) and the peak LR (A vs D, B vs C).
- **C2:** differs from C only in the order of the Italian training documents.
- **No effect from the seed.** It has no effect in these runs: dropout is 0, the loaders read sequentially, and streams never wrap. So run-to-run variation was measured with a data-order replicate rather than a seed change (§5.4).

### 2.3 Parameter inventory

| Quantity | Value |
|---|---:|
| Unique parameters during training | 146,496,016 |
| Trainable | 146,496,016 (all) |
| Muon group (hidden matrices) | 87,736,320 |
| AdamW group (embeddings, norms and other parameters that are not hidden matrices) | 58,759,696 |
| Active per token / deployed | 146,496,016 / 146,496,016 |
| Auxiliary heads, adapters, new vocabulary | none |

Architecture (unchanged):
- 18 layers, d_model 640, d_ff 3072;
- 8 heads with 2 KV heads, head_dim 64;
- local window 256 with the pattern `GGLLLGLLLGLLLGLLLG`, and no positional encoding on global layers;
- PLE dim 64, vocabulary 32,768, context 2048.

### 2.4 Lineage and training objective

- **Lineage.** Base `final_l3_mix.pt`: 305,175 updates × 163,840 = 49,999,872,000 tokens. It is followed by one Italian continued-pretraining stage per arm. Each run's checkpoint records this lineage (`lineage` field).
- **Objective.** Full-vocabulary next-token CE (no sampled softmax), computed with Liger's fused linear-CE kernel. The pilots confirmed that this loss matches the reference path (ledger, probes).
- **Optimizer.**
  - MuonAdamW from the course's `muon.py`: Muon for hidden matrices (momentum 0.95, 5 Newton–Schulz steps, weight decay 0.1) and AdamW for the rest (betas 0.9/0.95, weight decay 0).
  - Gradient clipping at 1.0; non-finite loss or gradient stops the run.
- **Schedule: warmup–stable–decay (WSD).** 100 warmup updates (16,384,000 tokens), a stable phase to update 4,882, then linear decay to 0 over the last 1,221 updates (20%).

### 2.5 Token accounting (per arm)

| Arm | Italian tokens | English replay tokens | Total adaptation tokens | Inherited | Repeats |
|---|---:|---:|---:|---:|---|
| A, D | 999,915,520 | 0 | 999,915,520 | 49,999,872,000 | none |
| B, C | 799,932,416 | 199,983,104 | 999,915,520 | 49,999,872,000 | none |
| C2 | 799,932,416 | 199,983,104 | 999,915,520 in the final model's lineage, **plus 11,468,800 recomputed exposures** (70 updates replayed after a crash, §6) | 49,999,872,000 | none |

- **Replay order.** The `IIIIE` replay cycles per microbatch: each update has 16 Italian and 4 English microbatches.
- **Stream coverage.** Italian streams are read once, from the start: 91.9% of the 1,088,568,926-token training stream for A/D and 73.5% for B/C/C2. The trainer refuses a schedule that would wrap a stream.
- **English replay data.** The first 199,983,104 tokens of the canonical `stage1_l2.bin` (Ultra-FineWeb English, SHA256 `9f00d14a…e454`, re-verified). These are English data of the base model's kind. Whether these exact documents were in the 50B model's pretraining data is not established, because the 50B run used different data.

### 2.6 Italian corpus

- **Source:** FineWeb-2 `ita_Latn`, `train` split, Hugging Face commit `af9c13333eb981300149d5ca60a8e9d659b276b9`, licence ODC-By 1.0. The source already applies language identification and per-language MinHash deduplication.
- **Sampling:**
  - 1,000,000 documents from 1,050 Parquet row groups, drawn uniformly without replacement from all 238,995 row groups (238,984,437 rows), seed 1337;
  - minimum 200 characters;
  - 6,487 navigation or advertising lines removed.
  - The first attempt, using `datasets` streaming shuffle, was killed for running out of memory (OOM) and is kept in the ledger.
- **Split:**
  - whitespace normalisation, then exact deduplication by SHA256 (0 duplicates found);
  - then a document-disjoint 90/5/5 assignment by salted SHA256 of the normalised text (salt `miniple-trackF-v1`).
  - Result: 900,096 / 49,992 / 49,912 documents (train/dev/test).
- **Contamination scan (`scripts/check_contamination.py`).**
  - Method: word n-grams (n = 13; n = 8 for items of 8–12 words) from every item, prompt plus answer choices, of the Italian benchmarks at their pinned revisions, matched against the training documents.
  - Items flagged: Evalita FAQ 35/401 (8.7%), MultiBLiMP 23/2,999, Evalita WIC 4/500, HS 4/1,763, SA 2/2,000, AT 1/500, HellaSwag-it 1/9,193, and 0 on the other tasks.
  - The 43 training documents containing a match were removed before tokenisation, leaving **900,053 training documents**.
  - Dev and test are not trained on, so they were not filtered.
- **Packing.** Each document is `[<|bos|>] + tokens`, with no truncation and no document crossing a file.
  - Train: 1,088,568,926 tokens, SHA256 `76915ef8…4b45`.
  - Dev: 60,383,387 tokens, `9f486760…2c9f33`.
  - Test: 60,721,268 tokens, `2ca88d50…ad48c`.

**Tokenizer statistics** (frozen course tokenizer, SHA256 `78025606…4272`):

| | Italian train | Italian dev | Italian test | English (frozen L2 validation) |
|---|---:|---:|---:|---:|
| Tokens per UTF-8 byte | 0.3631 | 0.3632 | 0.3631 | 0.2142 |
| Tokens per character | 0.3679 | 0.3679 | 0.3678 | 0.2152 |
| Bytes per token | 2.754 | – | – | 4.668 |
| Tokens per whitespace word | 2.375 | – | – | 1.342 |
| Single-byte token fraction | 0.217 | – | – | 0.130 |
| Vocabulary used | 99.3% | – | – | 97.8% |
| Document tokens: median / p95 / max | 697 / 3,672 / 207,403 | – | – | 451 / 2,586 / 43,120 |
| Documents longer than 2,047 tokens | 13.6% | – | – | 6.9% |

Italian costs **1.70× as many tokens per byte** as English with this tokenizer. Italian losses are therefore also reported in bits per byte, which does not depend on the tokenizer: the summed target CE divided by ln 2 × the exact UTF-8 bytes of those targets (BOS targets add loss but no bytes).

### 2.7 Evaluation protocol

| Measurement | Definition | Script |
|---|---|---|
| Italian held-out loss | Mean full-vocabulary next-token CE over the first 512×2048 targets of `it_dev.bin` / `it_test.bin` (batch 8), plus bits/byte | `scripts/evaluate_italian_loss.py` |
| English retention: loss | Frozen L2 protocol: first 128×2048 targets of `val_l2.bin`, batch 20, bf16 | `scripts/evaluate_loss.py` |
| English retention: tasks | HellaSwag, PIQA, ARC-Easy, ARC-Challenge, zero-shot, full sets, no `--limit`, 0 truncated requests | `scripts/evaluate.py` |
| Italian benchmarks | MultiBLiMP-ita, Global-PIQA (non-parallel, cloze, ita), XCOPA-it, HellaSwag-it, ARC-it, LAMBADA-OpenAI-MT-it; zero-shot | `scripts/evaluate_italian.py` |
| Evalita-LLM | `evalita-mp_mc` multiple-choice group (TE, AT, FAQ, SA, HS, WIC), mean over its six prompts, metrics as defined by the task (acc or F1) | `scripts/evaluate_italian.py --tasks evalita-mp_mc` |
| In-training curves | Every 100 updates: Italian dev prefix (128×2048) and frozen English L2 (128×2048) | `adapt_italian.py` |
| Paired uncertainty | Per-sequence CE of all six models on the same 512 Italian and 128 English sequences (batch 1); paired SE of the differences | `scripts/paired_loss_noise.py` |
| Samples | Six fixed Italian and two English prompts, greedy and sampled (T 0.8, top-k 20, top-p 0.95, seed 1337), 64 tokens | `scripts/sample_italian.py` |

- **Pinned versions.** lm-evaluation-harness is pinned to commit `d6de81643928d653435c431bae19945d41d32520`. Every Hugging Face dataset is forced to the revision listed in `scripts/evaluate_italian.py` (resolved 2026-12-07), and an unpinned dataset aborts the run.
- **Native vs translated tasks.** MultiBLiMP, Global-PIQA (non-parallel) and Evalita are native Italian. HellaSwag-it and ARC-it (machine-translated, `alexandrainst/m_hellaswag` and `alexandrainst/m_arc`), XCOPA-it and LAMBADA-it (`lambada_openai_mt_it`, machine-translated) are translations. Following the track text, translated results alone are not taken as evidence of broad Italian ability.
- **Test split.** All decisions used the dev split. The test split was evaluated **once**, on 2026-12-10, after the set of arms was final. It confirmed the dev ranking.

## 3. Reproduction

**Environment.**
- RTX 3060 12 GB (UUID `GPU-95217e3a-a09f-77ed-89b8-6f86c4eda27c`), driver 591.59, power limit 170 W (default policy, unchanged), under WSL2 (Linux 6.18).
- i7-12700F with 20 threads, 11 GiB RAM visible to WSL, 1 TB WSL2 virtual disk.
- Python 3.12.16, torch 2.8.0+cu128, triton 3.4.0, numpy 2.5.5, tokenizers 0.23.3, datasets 5.0.1.
- Full package list: `runs/base_50b_eval/environment.txt`.
- All packages come from the course installer (`scripts/install.sh`, including FlashAttention 2.8.3.post1 and Liger 0.8.4) and `requirements-eval.txt`. No dependency was added.
- The course's Liger fused loss with `torch.compile` raised throughput from about 9.4k to 22.6k tok/s at the 4×20 geometry, with the same loss (probes in the ledger).
- **Hardware differs from the protocol's RTX 3090.** Timings are not comparable with the 3090 reference.

**Code.** Branch `track-f`, base commit `6df7726`. All Track F code is new files; no course file was modified:
- `adapt_italian.py`, `italian_data.py`, `split_italian.py`, `prepare_italian.py`;
- `scripts/*italian*`, `scripts/run_*.sh`, `scripts/eval_track_f.sh`, `scripts/check_contamination.py`, `scripts/permute_italian_train.py`;
- `scripts/paired_loss_noise.py`, `scripts/sample_italian.py`, `scripts/summarize_track_f.py`, `scripts/analyze_track_f.py`, `scripts/plot_adaptation.py`;
- `tests/test_italian_pipeline.py`.

*Record the commit hash of the submitted tree here.*

**Commands, in order** (from the repository root, after `docs/SETUP.md` and the verified 3B data download):

```bash
python split_italian.py --out-dir data/italian_raw_v1 --max-docs 1000000
python scripts/check_contamination.py --split-dir data/italian_raw_v1 --split train \
    --out reports/track_f/contamination_italian_v1.json
python prepare_italian.py --split-dir data/italian_raw_v1 --out-dir data/italian_v1 \
    --exclude-ids reports/track_f/contamination_italian_v1.json
DATA_DIR=data/italian_v1 bash scripts/run_lr_pilots.sh
DATA_DIR=data/italian_v1 bash scripts/run_main_arms.sh      # applies the LR rule, then arms A and B
DATA_DIR=data/italian_v1 bash scripts/run_arm_c.sh
DATA_DIR=data/italian_v1 bash scripts/run_arm_d.sh
python scripts/permute_italian_train.py --source-dir data/italian_v1 \
    --out-dir data/italian_v1_order1338 --seed 1338
DATA_DIR=data/italian_v1_order1338 OUT_DIR=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338 \
    bash scripts/run_arm_c.sh                                # replicate C2
CHECKPOINT=<final_italian.pt> OUT_DIR=<run>/eval SPLITS=dev bash scripts/eval_track_f.sh   # each model
bash scripts/run_final_evals.sh                             # paired losses, samples, then the test split
python scripts/summarize_track_f.py --run base=runs/base_50b_eval --run A=runs/it_cpt_1b_A_it/eval \
    --run B=runs/it_cpt_1b_B_replay20/eval --run C=runs/it_cpt_1b_C_replay20_lr0p25x/eval \
    --run C2=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338/eval --run D=runs/it_cpt_1b_D_it_lr0p25x/eval \
    --splits dev test --out reports/track_f/results_final
python scripts/analyze_track_f.py --summary reports/track_f/results_final.json \
    --paired dev=reports/track_f/paired_loss_dev_final.json \
    --paired test=reports/track_f/paired_loss_test_final.json --out reports/track_f/analysis_final
python scripts/plot_adaptation.py runs/it_cpt_1b_A_it runs/it_cpt_1b_B_replay20 \
    runs/it_cpt_1b_C_replay20_lr0p25x runs/it_cpt_1b_C2_replay20_lr0p25x_order1338 \
    runs/it_cpt_1b_D_it_lr0p25x --out reports/track_f/adaptation_final.png
python -m unittest discover -s tests -v                     # CPU correctness checks
```

**Resume and inference.**
- **Resume:** the run scripts resume automatically from `<run>/latest.pt` (saved every 100 updates). Resume checks the run's lineage, data fingerprints and replay pattern, and refuses a foreign or mismatched checkpoint.
- **Inference:**

  ```bash
  python scripts/sample_italian.py --checkpoint NAME=<final_italian.pt> --out <prefix>
  ```

  This uses the course KV-cache generator with no compile and no CUDA graphs.

**Seeds and hashes.**
- Seed 1337 for all runs. Italian document order seed 1338 for C2 only.
- Data and checkpoint hashes: §7.

**Correctness checks and their outputs.**
- **CPU tests: 59 pass**, 15 of them in `tests/test_italian_pipeline.py`. They cover:
  - disjoint splits;
  - the BOS packing round trip;
  - the exact token-to-byte table used for bits per byte;
  - base-model evaluation equivalence with the course trainer, the no-wrap guard and bitwise resume;
  - replay token accounting and row-group sampling;
  - the contamination scanner and dataset pinning;
  - the per-sequence loss averaging to the trainer's evaluation;
  - the document permutation (same documents, identical dev/test);
  - resume reconciliation in plots and the analysis rules.
- **Step-0 evaluation.** In every run it reproduces the base model: Italian dev prefix 4.2380, English 2.7997.
- **Base-model parity with the supplied 50B evaluation (3090).** English L2 CE 2.79969 vs 2.79972. HellaSwag `acc_norm` 0.3925 vs 0.3923, PIQA `acc` 0.6746 vs 0.6795, ARC-E `acc` 0.5854 vs 0.5838, ARC-C `acc_norm` 0.2799 vs 0.2765. All are within 0.5 SE, so the 3060 software stack measures the same model.
- **Paired per-sequence means** match the batched evaluations within 0.0004.
- **Checkpoint hashes** match the hashes recorded in each run's `metrics.jsonl`.
- **Samples are deterministic.** All 64 base/A/B/C samples from 2026-12-09 were reproduced byte-for-byte on 2026-12-10.
- **C2 resume after the crash** matches the pre-crash log: identical token counts, 10-step mean loss 2.354383 vs 2.354385 at update 2,120 (not bitwise on GPU).

## 4. Results

### 4.1 Main table

All CE values are full-vocabulary next-token CE in nats/token. Each run's "Italian test CE < base" check is the pre-registered success criterion. Time to target does not apply: Track F has a fixed budget.

| Configuration | Total / trainable params | Adaptation tokens (IT + EN) | English L2 CE (fixed protocol) | Italian test CE | Italian test bpb | Italian test CE < base? | GPU-hours (training) | Peak VRAM alloc / reserved |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Base 50B (control, our measurement) | 146,496,016 / – | 0 | 2.7997 | 4.2225 | 2.2093 | – | – | – |
| Base 50B (supplied 3090 evaluation, historical) | 146,496,016 / – | 0 | 2.7997 | – | – | – | – | – |
| A: Italian only, 1× LR | 146,496,016 / all | 999,915,520 + 0 | 4.4080 | **1.9420** | **1.0161** | yes | 13.07 | 5.66 / 6.15 GiB |
| B: 20% replay, 1× LR | 146,496,016 / all | 799,932,416 + 199,983,104 | 3.1541 | 1.9738 | 1.0327 | yes | 12.72 | 5.66 / 6.15 GiB |
| C: 20% replay, 0.25× LR | 146,496,016 / all | 799,932,416 + 199,983,104 | **2.9836** | 2.0216 | 1.0578 | yes | 13.18 | 5.66 / 6.15 GiB |
| C2: C, other Italian order | 146,496,016 / all | 799,932,416 + 199,983,104 (+11,468,800 replayed) | 2.9851 | 2.0213 | 1.0576 | yes | 14.72 | 5.66 / 6.41 GiB |
| D: Italian only, 0.25× LR | 146,496,016 / all | 999,915,520 + 0 | 3.9313 | 1.9816 | 1.0368 | yes | 14.65 | 5.66 / 6.15 GiB |

Full results with dev and test: [`results_final.md`](results_final.md) / [`.json`](results_final.json).

| Model | Italian dev CE | Italian dev bpb | Italian test CE | Italian test bpb | English L2 CE | ΔEnglish vs base |
|---|---:|---:|---:|---:|---:|---:|
| base | 4.1974 | 2.1924 | 4.2225 | 2.2093 | 2.7997 | – |
| A | 1.9594 | 1.0235 | 1.9420 | 1.0161 | 4.4080 | +1.608 |
| B | 1.9860 | 1.0374 | 1.9738 | 1.0327 | 3.1541 | +0.354 |
| C | 2.0345 | 1.0627 | 2.0216 | 1.0578 | 2.9836 | +0.184 |
| C2 | 2.0338 | 1.0623 | 2.0213 | 1.0576 | 2.9851 | +0.185 |
| D | 1.9965 | 1.0428 | 1.9816 | 1.0368 | 3.9313 | +1.132 |

### 4.2 Paired differences, with SE over the same held-out sequences

From [`analysis_final.md`](analysis_final.md):

| Difference | Italian dev | Italian test | English L2 |
|---|---:|---:|---:|
| B − A (effect of replay at 1× LR) | +0.0265 ± 0.0026 | +0.0317 ± 0.0016 | −1.2545 ± 0.0194 |
| D − A (effect of 0.25× LR without replay) | +0.0370 ± 0.0014 | +0.0396 ± 0.0011 | −0.4768 ± 0.0088 |
| C − B (effect of 0.25× LR with replay) | +0.0483 ± 0.0010 | +0.0480 ± 0.0009 | −0.1700 ± 0.0045 |
| C − D (effect of replay at 0.25× LR) | +0.0379 ± 0.0021 | +0.0401 ± 0.0012 | −0.9477 ± 0.0144 |
| (D − A) − (C − B) (interaction) | −0.0114 ± 0.0009 | −0.0085 ± 0.0008 | −0.3068 ± 0.0086 |
| C2 − C (data-order replicate) | −0.0005 ± 0.0006 | −0.0004 ± 0.0005 | +0.0014 ± 0.0008 |

These SEs cover evaluation-sample noise only. Training variation is in §5.4.

### 4.3 Pre-registered decisions

| Rule (registered before the result) | Outcome |
|---|---|
| LR pilot rule: lowest final Italian dev CE after 300 updates; prefer the lower peak within 0.01 nats | 1× chosen. 0.5× was 0.059 nats worse, 0.25× 0.188 worse (table below). |
| Success: Italian test CE below the base model's | Met by all arms (4.2225 → 1.94–2.02). |
| Replay counts as better only if it reduces the English CE increase by more than it raises the Italian CE | Met: −1.2545 English vs +0.0317 Italian test. |
| C: final English CE below B's by more than 0.02 | Met: −0.1700 ± 0.0045. |
| D (1): English CE of D below A's 4.408 by more than 0.02 | Met: −0.4768 ± 0.0088. |
| D (2): report the interaction (D−A)−(C−B) with paired SEs | −0.3068 ± 0.0086 English, −0.0085 ± 0.0008 Italian test. The LR effect is much larger without replay. |
| D (3): which lever costs less Italian per nat of English protected | Replay, in both LR settings (§4.4). |
| C2: run SD ≈ \|C2 − C\|/√2; an arm difference is robust if it exceeds 3 SD | Every loss difference and both interactions pass (SD 0.0005 Italian dev, 0.0003 Italian test, 0.0011 English). See §5.4 for the one-degree-of-freedom caveat. |

**LR pilots** (Italian only, 300 updates = 49,152,000 tokens; Italian dev prefix 128×2048; 0.71–0.72 GPU-hours each):

| Peak LR (Muon / AdamW) | Italian dev CE | Italian bpb | English L2 CE | ΔEnglish |
|---|---:|---:|---:|---:|
| 0.25× (2e-4 / 1.5e-4) | 2.5872 | 1.3481 | 3.2696 | +0.470 |
| 0.5× (4e-4 / 3e-4) | 2.4576 | 1.2806 | 3.5558 | +0.756 |
| 1× (8e-4 / 6e-4) | 2.3990 | 1.2500 | 4.0398 | +1.240 |

### 4.4 English protected per nat of Italian lost

Percentile bootstrap 95% over sequences. English gained = reduction in English L2 CE; Italian lost = increase in Italian CE.

| Step | Italian dev: ratio [95%] | Italian test: ratio [95%] |
|---|---|---|
| Replay at 1× LR (A → B) | 47.3 [40.2, 59.6] | 39.6 [36.0, 44.3] |
| Replay at 0.25× LR (D → C) | 25.0 [22.6, 28.4] | 23.6 [22.2, 25.4] |
| Lower LR without replay (A → D) | 12.9 [11.9, 14.1] | 12.0 [11.3, 12.9] |
| Lower LR with replay (B → C) | 3.5 [3.3, 3.8] | 3.5 [3.3, 3.8] |

### 4.5 English retention benchmarks

Zero-shot, full sets. The protocol's headline metric for each task is in bold. ± values are the harness SE (HellaSwag ±0.005, PIQA ±0.011, ARC-E ±0.010, ARC-C ±0.013).

| Model | HellaSwag **acc_norm** / acc | PIQA **acc** / acc_norm | ARC-E **acc** / acc_norm | ARC-C **acc_norm** / acc |
|---|---|---|---|---|
| base (ours) | **0.3925** / 0.3308 | **0.6746** / 0.6654 | **0.5854** / 0.5206 | **0.2799** / 0.2602 |
| base (supplied, 3090) | **0.3923** / 0.3293 | **0.6795** / 0.6687 | **0.5838** / 0.5210 | **0.2765** / 0.2602 |
| A | **0.2814** / 0.2720 | **0.5544** / 0.5539 | **0.3207** / 0.3199 | **0.2235** / 0.1689 |
| B | **0.3205** / 0.2929 | **0.6268** / 0.6126 | **0.4954** / 0.4478 | **0.2389** / 0.2082 |
| C | **0.3548** / 0.3099 | **0.6458** / 0.6431 | **0.5189** / 0.4798 | **0.2654** / 0.2304 |
| C2 | **0.3515** / 0.3120 | **0.6507** / 0.6425 | **0.5278** / 0.4785 | **0.2611** / 0.2338 |
| D | **0.3025** / 0.2859 | **0.5822** / 0.5930 | **0.3725** / 0.3641 | **0.2381** / 0.1834 |

### 4.6 Italian benchmarks

Zero-shot, pinned revisions. ± is the harness SE; N is the number of items. Chance level depends on the task.

| Task (N) | Native? | base | A | B | C | C2 | D |
|---|---|---:|---:|---:|---:|---:|---:|
| MultiBLiMP-ita acc (2,999) | native | 0.561 ± 0.009 | 0.944 ± 0.004 | 0.944 ± 0.004 | 0.936 ± 0.005 | 0.933 ± 0.005 | 0.938 ± 0.004 |
| Global-PIQA ita acc (100) | native | 0.51 ± 0.05 | 0.61 | 0.60 | 0.56 | 0.65 | 0.63 |
| Global-PIQA ita acc_norm | native | 0.48 ± 0.05 | 0.59 | 0.56 | 0.62 | 0.66 | 0.63 |
| XCOPA-it acc (500) | translated | 0.494 ± 0.022 | 0.558 | 0.548 | 0.550 | 0.544 | 0.530 |
| HellaSwag-it acc | translated | 0.2640 ± 0.0046 | 0.2843 | 0.2898 | 0.2872 | 0.2864 | 0.2876 |
| HellaSwag-it acc_norm (9,193) | translated | 0.2898 ± 0.0047 | 0.3111 | 0.3118 | 0.3147 | 0.3148 | 0.3136 |
| ARC-it acc | translated | 0.1856 ± 0.011 | 0.1839 | 0.1908 | 0.1873 | 0.1762 | 0.1754 |
| ARC-it acc_norm (1,169) | translated | 0.2412 ± 0.013 | 0.2447 | 0.2429 | 0.2318 | 0.2378 | 0.2344 |
| LAMBADA-it acc (5,153) | translated | 0.0745 ± 0.004 | 0.1663 | 0.1774 | 0.1717 | 0.1717 | 0.1655 |
| LAMBADA-it perplexity | translated | 40,339 | 414.4 | 402.8 | 430.2 | 452.4 | 443.3 |

**Evalita-LLM multiple choice** (native Italian; mean over the six prompts of each task; SE about 0.005–0.010 where reported):

| Task (metric) | base | A | B | C | C2 | D |
|---|---:|---:|---:|---:|---:|---:|
| Group mean `evalita-mp_mc` (acc) | 0.3155 | 0.2989 | 0.3027 | 0.2981 | 0.2964 | 0.2941 |
| Textual entailment (acc) | 0.5167 | 0.4725 | 0.4858 | 0.4829 | 0.4767 | 0.4717 |
| Admission test (acc) | 0.1990 | 0.1860 | 0.1883 | 0.1750 | 0.1773 | 0.1787 |
| FAQ (acc) | 0.2602 | 0.2664 | 0.2627 | 0.2672 | 0.2652 | 0.2610 |
| Sentiment (F1) | 0.3467 | 0.3283 | 0.3364 | 0.3713 | 0.3638 | 0.3770 |
| Hate speech (F1) | 0.6140 | 0.5487 | 0.5331 | 0.5798 | 0.5312 | 0.5479 |
| Word in context (F1) | 0.4441 | 0.4357 | 0.3401 | 0.4445 | 0.3919 | 0.4317 |

Full outputs, including per-prompt scores, are in `runs/*/eval/italian_benchmarks.json` and `runs/*/eval/evalita_mc.json`.

### 4.7 Curves

![Training CE, Italian dev CE and frozen English L2 CE against adaptation tokens for all arms](adaptation_final.png)

[`adaptation_final.png`](adaptation_final.png) plots every 100-update evaluation of each arm against adaptation tokens; the dotted line is the base model. The data are in each run's `metrics.jsonl`, events `train`, `validation_it` and `validation`. Schedule boundaries for every arm:
- warmup ends at update 100 (16.4M tokens);
- the stable phase ends at update 4,882 (800M tokens);
- linear decay to 0 runs until update 6,103.

Selected points (Italian dev prefix CE / English L2 CE):

| Update (tokens) | A | B | C | D |
|---|---|---|---|---|
| 0 | 4.238 / 2.800 | 4.238 / 2.800 | 4.238 / 2.800 | 4.238 / 2.800 |
| 100 (16.4M, end of warmup) | 2.865 / 3.571 | 2.914 / 3.144 | 3.185 / 2.868 | 3.154 / 2.990 |
| 500 (81.9M) | 2.351 / 4.324 | 2.398 / 3.314 | 2.505 / 2.952 | 2.445 / 3.444 |
| 3,000 (491.5M) | 2.111 / 4.611 | 2.154 / 3.335 | 2.166 / 3.022 | 2.113 / 3.843 |
| 4,800 (786.4M, late stable) | 2.071 / 4.647 | 2.107 / 3.329 | 2.107 / 3.042 | 2.062 / 3.985 |
| 6,103 (999.9M, final) | 1.964 / 4.408 | 1.994 / 3.154 | 2.042 / 2.984 | 2.001 / 3.931 |
| English maximum | 4.727 @ 4,500 | 3.347 @ 1,000 | 3.042 @ 4,900 | 4.012 @ 4,900 |

## 5. Interpretation

### 5.1 What the 2×2 design establishes

- **Replay is the main lever for retaining English.** At either peak LR, 20% replay cuts the English CE increase by roughly three-quarters or more:
  - +1.608 → +0.354 at 1× (78%);
  - +1.132 → +0.184 at 0.25× (84%).
- **Replay's Italian cost is small.** It is 0.032–0.040 nats on test (1.6–2.0% of the Italian CE).
- **The lower peak LR helps English in both settings, but its value depends on replay.**
  - Without replay it removes 0.477 nats of English loss.
  - With replay it removes only 0.170, because replay has already removed most of the damage.
  - Its Italian cost (0.040–0.048 nats) is similar in both settings, so it is the expensive lever: 3.5–13 nats of English per nat of Italian, against 24–47 for replay.
- **For a fixed 1B-token budget, replay at the full LR (B) is the best Italian/English compromise** among the arms tested:
  - B is within 0.032 nats of the best Italian test CE (A);
  - B keeps English CE at 3.154.
  - If English retention matters more, C trades a further 0.048 nats of Italian for a further 0.170 nats of English.
- **These findings agree with the literature.** Ibrahim et al. (2024) report that small replay fractions mitigate forgetting and that a lower maximum LR reduces forgetting but adapts less; Gupta et al. (2023) report the upstream/downstream trade-off of the maximum LR. Here both are measured on a 146M model adapting to a new language with an English tokenizer.

### 5.2 Dynamics: where forgetting happens

- **Most English damage happens during re-warming.**
  - For A, English CE rises from 2.800 to 3.571 within the 100 warmup updates (16.4M tokens), and to 4.324 by update 500.
  - Italian improves just as fast: 4.238 → 2.865 by the end of warmup.
- **With replay, English reaches a plateau.**
  - B stays at 3.31–3.35 from update 500 to the end of the stable phase.
  - C drifts slowly from 2.95 to 3.04.
- **Without replay it keeps rising.** D rises steadily from 3.44 to 3.99 over the same span, and A from 4.32 to about 4.65. A lower LR only slows the drift; replay sets an equilibrium.
- **The final LR decay improves both languages in every arm.**
  - English: A 4.647 → 4.408, B 3.329 → 3.154, C 3.042 → 2.984, D 3.985 → 3.931.
  - Italian prefix CE: A 2.071 → 1.964, B 2.107 → 1.994.
- **The 1× arms gain more during the decay.** D was slightly ahead of A on Italian late in the stable phase (2.062 vs 2.071 at update 4,800), but A finished 0.037 nats better on dev. A higher peak LR may store more Italian that the decay then consolidates.

### 5.3 Could something else explain the results?

- **Data.**
  - All A–D arms read the same Italian documents in the same order.
  - B/C see 20% fewer Italian tokens than A/D, because total tokens are held fixed (compute-equivalent replay, as in Ibrahim et al.). The Italian cost of replay therefore mixes "fewer Italian tokens" with "interference from English". This design cannot separate the two.
  - The English replay comes from one stream, read in the same order in every replay arm.
- **Batch size and precision.** Identical in all arms: 163,840 tokens per update, same microbatch geometry, bf16 autocast.
- **Tuning budget.**
  - The 1× LR was selected on 300-update Italian-only pilots, which favour high LRs (Italian CE was still falling steeply). The rule also ignores English.
  - C and D reuse the 0.25× pilot value without further tuning. Neither lever was tuned per arm, so the comparison is of two fixed settings, not of optimally tuned methods.
- **Measurement.**
  - All models share the evaluators, sequences and batch settings.
  - The English L2 measurement is the frozen course protocol.
  - The paired per-sequence analysis reproduces the batched means within 0.0004.
  - The base model reproduces the supplied 3090 evaluation within 0.5 SE.

### 5.4 Size of effects relative to variability

**Evaluation noise.** Paired SEs are 0.0005–0.0026 nats for Italian and 0.0008–0.019 for English. Every arm difference in §4.2 is at least 10 paired SEs from zero.

**Training variability.**
- C2 differs from C only in Italian document order. Data fingerprints were verified: Italian `4ca35ae6…` vs `c5368c31…`, same English stream.
- C2 reproduces C closely:
  - final: −0.0005 Italian dev, −0.0004 Italian test, +0.0014 English;
  - all 58 in-training evaluations from update 500 on: |C2 − C| ≤ 0.0045 Italian and ≤ 0.0039 English. These are autocorrelated, so they support the final numbers rather than add independent evidence.
- Under the pre-registered rule (run SD ≈ |C2−C|/√2; robust if the difference exceeds 3 SD), every loss difference between arms passes.
- **The caveat is that one pair gives an SD with one degree of freedom**, whose 95% upper bound is 31.9× the estimate. Applying the rule at that worst case:
  - **English:** all differences and the interaction still pass. The English conclusions (§5.1) are robust.
  - **Italian test:** B−A, C−B, D−A and C−D still pass. On dev they do not.
  - **Italian interaction (−0.009 to −0.011):** does not pass on either split.
- So the ranking of Italian costs is well supported by the point estimate, but it rests on a single replicate.
- C2 also varies only the Italian order. The English replay order, the seed and GPU non-determinism are shared, so it does not cover every source of variation.

**Benchmarks.**
- For most tasks, C2 − C lies within the benchmark's own sampling noise (z ≤ 1.3).
- **Evalita hate-speech F1 (−0.049, z 6.7) and word-in-context F1 (−0.053, z 4.8) are the exceptions.** They change between near-identical models far more than their SE suggests.
  - The swings come from single prompts: HS prompt 3 0.445 → 0.219, WIC prompt 3 0.658 → 0.408.
  - The other prompts sit near 0.62–0.66 or near 0. That pattern is consistent with prompts flipping between nearly one-class predictions.
- **Differences between arms on these two F1 metrics should not be interpreted.**

### 5.5 Italian benchmarks: what changed and what did not

- **Clear gains:**
  - grammatical agreement (MultiBLiMP-ita +0.38, the largest effect of any benchmark);
  - word prediction in context (LAMBADA-it accuracy ×2.2–2.4, perplexity from 40,339 to about 400–450).
- **Small gains:**
  - XCOPA-it: +0.036 to +0.064. The SE of a difference is about 0.031, so each is individually marginal.
  - HellaSwag-it: +0.021 to +0.025 `acc_norm`, about 3 SE of the difference.
- **No gain:**
  - ARC-it, which needs science knowledge;
  - Evalita multiple choice, which is at or slightly below the base model. For example, textual entailment, a binary task, falls from 0.517 (near chance) to 0.47–0.49.
- **Global-PIQA** (100 items, SE 0.05) is too small to separate the arms.
- **Interpretation.** 1B tokens give a 146M model Italian grammar and fluency but little transferable knowledge or task skill. Most of the remaining tasks also stay near chance for the base model in English (ARC-C 0.28).
- **Replay and the lower LR barely change these benchmarks.** The differences between adapted models are mostly within 2 SE, apart from MultiBLiMP, where the 0.25× arms are 0.006–0.012 lower.

### 5.6 Representative outputs and failures

From [`samples_dev_final.md`](samples_dev_final.md). The prompts and settings were fixed before any output was seen; texts are shortened here.

- **Base model in Italian: broken, mixed-language text.**
  - "Per preparare una buona pasta alla carbonara servono" → ", a la cosa, a la cosa, a la cosa…"
  - "Il Rinascimento fu un periodo" → " al paso de 1950 ao 1960 a lo que 1960…" (Spanish/Portuguese drift)
  - "Gentile cliente, la informiamo che" → " le 15 de septiembre 2020, il il il…"
- **Adapted models: fluent, grammatical Italian.**
  - Agreement: "Le ragazze che ho incontrato ieri erano molto" → " simpatiche e mi hanno fatto sentire a mio agio" (A, greedy). The feminine plural agreement is correct, which matches the MultiBLiMP gain.
  - Register: formal openings continue in a plausible administrative style (A: "…a seguito dell’approvazione delle linee guida per la gestione delle attività di prevenzione…").
- **Failure: fluent but false content.**
  - B (sampled): "La capitale d'Italia è la Sicilia. La capitale d'Italia è Catania, la città più grande d'Italia."
  - A (greedy): "Nel 1200, infatti, il re di Roma, Filippo II, decise di…"
  - Carbonara recipes list flour, butter and sugar, e.g. the list "1 kg di farina / 1 kg di burro / 1 kg di zucchero" (B, greedy). None of the 12 recipe outputs mentions guanciale, pancetta or pecorino.
- **Failure: repetition loops under greedy decoding,** in every model. For example, C: "…di cultura, di tradizioni, di storia, di storia, di storia…".
- **Failure: English forgetting is visible in text.**
  - The base model answers "The capital of France is" with "Paris, and the capital of the United States is Washington, D.C.".
  - After adaptation:
    - B (sampled): "Pau";
    - C (greedy): "Saint-Denis";
    - C2 (greedy): "Saint-Exupéry";
    - D (greedy): "the capital of France, the capital of France…";
    - A (sampled): "all around the planet".
  - Only A (greedy) and C (sampled) still produce "Paris".
- **Negative experiments and failed attempts** (all kept in the ledger):
  - The first corpus build (`datasets` streaming shuffle) ran out of memory at 70,000 documents.
  - The 8×10 memory probe spilled VRAM into system RAM under WSL2 and ran at 374 tok/s, which led to the 4×20 geometry.
  - The LR pilot rule picked the highest LR without considering English (§5.3).
  - The Evalita multiple-choice suite showed no adaptation gain.
  - C2 was interrupted by a machine restart (§6).

## 6. Cost and limitations

**Compute (RTX 3060 12 GB). Total about 75.1 GPU-hours, all attempts included.**

| Item | GPU-hours |
|---|---:|
| 5 memory and speed probes (approximate) | 0.37 |
| 3 LR pilots | 2.14 |
| Arm A | 13.07 |
| Arm B | 12.72 |
| Arm C | 13.18 |
| Arm D | 14.65 |
| Replicate C2 (4.38 before the crash + 10.34 after) | 14.72 |
| **Training subtotal** | **70.84** |
| Base evaluation (probe stage 1.5 h + dev loss) | 1.51 |
| Dev evaluations: A 0.44, B 0.43, C 0.40, D 0.55, C2 0.55 | 2.37 |
| Paired noise (first pass) and samples (first pass) | 0.08 |
| Final evaluations: paired dev/test, samples, test split | 0.34 |
| **Evaluation subtotal** | **4.29** |

- **CPU preprocessing:** corpus sampling and split 1,507 s; tokenisation and statistics 477 s; permutation for C2 16 s. The contamination scan was not timed.
- **Inherited pretraining:** 49,999,872,000 tokens on the supplied 50B checkpoint; that cost is not ours.
- **Interruptions and replay.**
  - The machine went down after 06:29 on 2026-12-10, during C2 (cause not identified). The GPU then sat idle for about 4.6 h until 11:03.
  - C2 resumed from update 2,100. Updates 2,101–2,170 (11,468,800 token exposures) were computed twice; the final model descends from the second copy.
  - Throughput dips of unknown origin (10–20k instead of 23k tok/s) lengthened D and C2. They change timing only, not the data or updates.
  - C2's `timing.jsonl` covers only the resumed segment. The total above is reconstructed from the logs.

**Limitations.**
1. **Hardware.** An RTX 3060 under WSL2 was used instead of the protocol's RTX 3090. GPU-hours and throughput are not comparable with 3090 numbers; the base-model parity check (§3) shows the measurements themselves agree.
2. **Statistics.** One run per arm, plus one data-order replicate of C. Claims are preliminary. The run-to-run SD has one degree of freedom (§5.4), and it covers Italian order only.
3. **Arms added after seeing results.** C was chosen after seeing the A/B dev curves, and D after A–C. Each one's hypotheses were registered before its own result, and all decisions used dev only.
4. **Development-set English.** The English L2 CE uses the public 128-sequence development set. The Italian test split is our own document-disjoint split, not an instructor-held-out set, and it was evaluated once.
5. **Tokenizer.** The English-trained tokenizer needs 1.70× as many tokens per byte on Italian. No tokenizer experiment was run; bits per byte is reported alongside CE.
6. **Contamination.**
   - Only the Italian training split was scanned against the Italian benchmark items (13/8-word n-grams); exact and near paraphrases below that length would be missed.
   - The English pretraining data of the 50B model was not checked against the translated benchmarks (HellaSwag-it, ARC-it, LAMBADA-it, XCOPA-it), whose English originals may be in it.
   - Near-duplicates across our Italian splits rely on the source's MinHash deduplication plus our exact deduplication.
7. **Evaluation coverage.**
   - Only Evalita's multiple-choice group was run; its generative tasks and ItaEval were not.
   - Per-item benchmark predictions were not logged, so the error analysis uses fixed-prompt samples rather than item-level benchmark errors.
   - Benchmark scores exist only for the final checkpoints, not as curves.
8. **Scope.** One budget (1B tokens), two replay ratios (0 and 20%) and two peak LRs (1× and 0.25×). Optimal settings and how the trade-off scales with budget are not established.
9. **Stopping rule.** The registered rule "Italian dev CE rising for 3 consecutive evaluations after warmup" was checked by hand from the logs rather than automated. It never triggered.

**Next experiment: resolve the largest uncertainty.** The Italian cost of replay (B−A, +0.027 dev / +0.032 test) is the decision-relevant number with the weakest evidence for run-to-run robustness. Repeat A and B with two more Italian document orders each (`permute_italian_train.py --seed 1339/1340`), giving three runs per arm, which allows a proper interval for B−A. This costs about 4 × 13 GPU-hours on the 3060.

## 7. Artifact index and references

**Checkpoints.** About 1.41 GB each; not in Git, so upload them to the course artifact storage. Load them with the scripts above (`--checkpoint NAME=PATH`).

| Model | Path | SHA256 |
|---|---|---|
| Base (supplied) | `baselines/50b/final_l3_mix.pt` | `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898` |
| A | `runs/it_cpt_1b_A_it/final_italian.pt` | `3e354c69b6a999e05bfb98c9c9bf851513b35f83c30cc5a1bc45f8965b8ab2fb` |
| B | `runs/it_cpt_1b_B_replay20/final_italian.pt` | `3e3bb3dada6e1da3b9b1b514e05f73339b33d6635a0d731938a88c202785b9b2` |
| C | `runs/it_cpt_1b_C_replay20_lr0p25x/final_italian.pt` | `dd843c55da8c4f87ddb34f9be8bb2e853ea32996f65443430a65775a20d60973` |
| C2 | `runs/it_cpt_1b_C2_replay20_lr0p25x_order1338/final_italian.pt` | `11d31eebeb4ddcebebd777c339fe869b567479ba0f54a1b4667bc8d269ac4899` |
| D | `runs/it_cpt_1b_D_it_lr0p25x/final_italian.pt` | `2bef50155945de016810472bb46983ae792fd310e0139aadc477d529ce00ecca` |
| Pilots 0.25× / 0.5× / 1× | `runs/it_pilot_lr*/final_italian.pt` | `7bc4d769…260b` / `699f9afe…5f09` / `8dad06ab…9965` |

**Data.**

| File | SHA256 |
|---|---|
| `data/italian_v1/it_train.bin` (1,088,568,926 tokens) | `76915ef8871b3ab022327ddc18442d445d25ce1ab6208bd86be9b93a939f4b45` |
| `data/italian_v1/it_dev.bin` | `9f4867605c1f05709bc15067a3de388d3963d7db137b7ea2c1314d36172c9f33` |
| `data/italian_v1/it_test.bin` | `2ca88d50ddd25a95846e2508da95be110f70e0197aabd71dc735377df93ad48c` |
| `data/italian_v1_order1338/it_train.bin` (C2) | `110aa33c80a3e65a5e23d06f97c2d78e1f70a1d0352a69d7a16a60152bbb2bd9` |
| `data/ultrafineweb_3b/stage1_l2.bin` (replay, canonical) | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `baselines/validation/val_l2.bin` (frozen English) | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
| `baselines/validation/tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |

Corpus manifests:
- `data/italian_raw_v1/split_metadata.json` (source revision, sampled row groups, filters, split hashes);
- `data/italian_v1/metadata.json` (tokenisation, statistics, excluded IDs);
- `data/italian_v1_order1338/metadata.json` (permutation provenance);
- `reports/track_f/contamination_italian_v1.json`.

**Logs and evaluations.**
- **Per run:** `runs/<run>/{metrics.jsonl, train.log, timing.jsonl, status}` and `runs/<run>/eval/*.json|*.log`.
- **Base model:** `runs/base_50b_eval/`, including `environment.txt` and `hardware.txt`.
- **Queue logs:** `runs/*_queue.log`.
- **Reports** (`reports/track_f/`):
  - `results_final.{md,json}`, `analysis_final.{md,json}`;
  - `paired_loss_{dev,test}_final.json` (per-sequence losses);
  - `samples_dev_final.{md,json}`, `adaptation_final.png`, `lr_selection.json`;
  - earlier intermediate tables, kept as a record.
- **Ledger and proposal:** `PROPOSAL.md`; result metadata: `result.json`.

**Sources and software.**
- FineWeb-2, `HuggingFaceFW/fineweb-2`, config `ita_Latn`, commit `af9c13333eb981300149d5ca60a8e9d659b276b9` (ODC-By 1.0; Common Crawl terms apply).
- Ultra-FineWeb English (course prepared 3B corpus; attribution in `docs/DATA_ATTRIBUTION.md`).
- Course tokenizer (nanochat family; `docs/DATA_ATTRIBUTION.md`).
- EleutherAI lm-evaluation-harness, commit `d6de81643928d653435c431bae19945d41d32520`.
- Benchmark datasets at the revisions in `scripts/evaluate_italian.py`:
  - MultiBLiMP `jumelet/multiblimp@de923efa`;
  - Global-PIQA `mrlbenchmarks/global-piqa-nonparallel@7394a871`;
  - XCOPA `cambridgeltl/xcopa@042f7895`;
  - m_hellaswag `alexandrainst/m_hellaswag@9d31dc98`;
  - m_arc `alexandrainst/m_arc@69b0991e`;
  - LAMBADA `EleutherAI/lambada_openai@900124bf`;
  - Evalita-LLM `evalitahf/*` (FAQ `c78458ff`, hate speech `59dd5c45`, sentiment `857e8f37`, textual entailment `0a8682cc`, word in context `40512989`, admission test `5643f1e8`).
- Liger-Kernel 0.8.4 (fused linear cross-entropy); FlashAttention 2.8.3.post1.
- Muon as implemented in the course `muon.py` (references in its header: K. Jordan's Muon write-up; Moonlight, arXiv:2502.16982).
- Ibrahim, A., Thérien, B., Gupta, K., Richter, M. L., Anthony, Q., Lesort, T., Belilovsky, E., Rish, I. (2024). *Simple and Scalable Strategies to Continually Pre-train Large Language Models.* arXiv:2403.08763v4. Read for this report: abstract and introduction (re-warming/re-decaying, replay, maximum-LR statements quoted in §2.1).
- Gupta, K., Thérien, B., Ibrahim, A., Richter, M. L., Anthony, Q., Belilovsky, E., Rish, I., Lesort, T. (2023). *Continual Pre-Training of Large Language Models: How to (re)warm your model?* arXiv:2308.04014v2. Read for this report: Sections 1–4 (re-warming loss increase, maximum-LR trade-off, warmup length).
