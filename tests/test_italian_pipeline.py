"""CPU checks for the Track F Italian pipeline: split -> pack -> adapt -> evaluate.

No network, GPU, real corpus or 50B checkpoint is needed: a tiny MiniPLE stands in
for the base model and a synthetic JSONL stands in for FineWeb-2.
"""
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import adapt_italian  # noqa: E402
from italian_data import FILES, load_italian_metadata, token_byte_lengths  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
TINY = dict(max_seq_len=16, n_layers=2, d_model=16, d_ff=32, n_heads=2, n_kv_heads=1, head_dim=8,
            local_window=4, attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked")


def italian_docs():
    words = ("casa città perché università già però così caffè lunedì più qualità "
             "andò mangiò virtù tribù è é à ò ù").split()
    rng = np.random.default_rng(0)
    docs = []
    for i in range(240):
        body = " ".join(rng.choice(words, size=60 + i % 40))
        docs.append(f"Documento {i}.\n{body}.\n\nSecondo paragrafo con «virgolette» e numeri {i * 7}.")
    return docs


class ItalianPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        docs = italian_docs()
        rows = [{"id": f"d{i}", "text": t, "url": f"https://example.it/{i}"} for i, t in enumerate(docs)]
        rows += [{"id": "dup", "text": docs[0] + "   "},  # whitespace-only duplicate
                 {"id": "short", "text": "troppo corto"},
                 {"id": "nav", "text": "Home\nMenu\n" + docs[1].replace("Documento 1.", "Documento uno.")}]
        cls.jsonl = root / "source.jsonl"
        cls.jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        cls.split_dir = root / "split"
        cls.run_split(cls.split_dir)
        cls.data_dir = root / "italian"
        subprocess.run([sys.executable, str(ROOT / "prepare_italian.py"), "--split-dir", str(cls.split_dir),
                        "--out-dir", str(cls.data_dir)], check=True, capture_output=True, cwd=ROOT)
        torch.manual_seed(0)
        cfg = MiniPLEConfig(**TINY)
        cls.base = root / "tiny_base.pt"
        torch.save({"model": MiniPLE(cfg).state_dict(), "model_config": asdict(cfg), "step": 9,
                    "schedule": {"tokens_per_step": 100}}, cls.base)
        cls.base_sha = hashlib.sha256(cls.base.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_split(cls, out_dir):
        subprocess.run([sys.executable, str(ROOT / "split_italian.py"), "--out-dir", str(out_dir),
                        "--input-jsonl", str(cls.jsonl), "--max-docs", "10000", "--min-chars", "100"],
                       check=True, capture_output=True, cwd=ROOT)

    def read_split(self, split):
        with gzip.open(self.split_dir / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def adapt_args(self, out_dir, *extra):
        return ["--base-checkpoint", str(self.base), "--expected-base-sha256", self.base_sha,
                "--data-dir", str(self.data_dir), "--out-dir", str(out_dir), "--train-tokens", "384",
                "--micro-batch", "2", "--grad-accum", "2", "--seq-len", "16", "--warmup-tokens", "64",
                "--eval-interval", "3", "--eval-sequences", "4", "--english-eval-sequences", "4",
                "--eval-batch", "2", "--log-interval", "2", "--save-interval", "0",
                "--device", "cpu", "--attn", "sdpa", "--loss-backend", "chunked", *extra]

    # ---- split_italian.py --------------------------------------------------
    def test_split_is_deterministic_deduplicated_and_document_disjoint(self):
        other = self.root / "split_again"
        self.run_split(other)
        meta = json.loads((self.split_dir / "split_metadata.json").read_text())
        again = json.loads((other / "split_metadata.json").read_text())
        self.assertEqual({s: v["sha256"] for s, v in meta["split"].items()},
                         {s: v["sha256"] for s, v in again["split"].items()})
        self.assertEqual(meta["scartati_duplicati"], 1)
        self.assertEqual(meta["scartati_corti"], 1)
        self.assertEqual(meta["righe_navigazione_rimosse"], 2)
        texts = {s: {" ".join(r["text"].split()) for r in self.read_split(s)} for s in ("train", "dev", "test")}
        self.assertFalse(texts["train"] & texts["dev"] or texts["train"] & texts["test"] or texts["dev"] & texts["test"])
        self.assertEqual(sum(len(v) for v in texts.values()), 241)
        self.assertTrue(all("url" in r for r in self.read_split("train") if r["id"].startswith("d")))

    # ---- prepare_italian.py ------------------------------------------------
    def test_packing_starts_every_document_with_bos_and_round_trips(self):
        meta = load_italian_metadata(self.data_dir, verify_hashes=("train", "dev", "test"))
        tok = Tokenizer.from_file(str(TOKENIZER))
        bos = meta["bos_token_id"]
        lengths = token_byte_lengths(TOKENIZER)
        for split in ("train", "dev", "test"):
            tokens = np.fromfile(self.data_dir / FILES[split], dtype=np.uint16).astype(np.int64)
            docs = self.read_split(split)
            starts = np.flatnonzero(tokens == bos)
            self.assertEqual(tokens[0], bos)
            self.assertEqual(len(starts), len(docs))
            bounds = list(starts[1:]) + [len(tokens)]
            for doc, begin, end in zip(docs, starts, bounds):
                ids = tokens[begin + 1:end].tolist()
                self.assertEqual(tok.decode(ids, skip_special_tokens=False), doc["text"])
                self.assertEqual(int(lengths[ids].sum()), len(doc["text"].encode("utf-8")))
            stats = meta["tokenizer_statistics"]["italian"][split]
            self.assertEqual(stats["tokens_with_bos"], len(tokens))
            self.assertEqual(stats["documents"], len(docs))
        self.assertIn("english_reference", meta["tokenizer_statistics"])

    def test_byte_table_matches_utf8_for_accents_and_emoji(self):
        tok = Tokenizer.from_file(str(TOKENIZER))
        lengths = token_byte_lengths(TOKENIZER)
        self.assertEqual(lengths[tok.token_to_id("<|bos|>")], 0)
        for text in ("Perché l'università è già chiusa? Così sia — 2026 🌍", "  spazi\n\n\tà"):
            ids = tok.encode(text, add_special_tokens=False).ids
            self.assertEqual(int(lengths[ids].sum()), len(text.encode("utf-8")))

    # ---- adapt_italian.py --------------------------------------------------
    def test_adaptation_logs_base_eval_counts_tokens_and_resumes_bitwise(self):
        straight, split = self.root / "straight", self.root / "split_run"
        adapt_italian.main(self.adapt_args(straight))
        adapt_italian.main(self.adapt_args(split, "--stop-after-steps", "4"))
        adapt_italian.main(self.adapt_args(split, "--resume", str(split / "latest.pt")))
        a = torch.load(straight / "final_italian.pt", weights_only=False)
        b = torch.load(split / "final_italian.pt", weights_only=False)
        for key in a["model"]:
            self.assertTrue(torch.equal(a["model"][key], b["model"][key]), key)
        self.assertEqual(a["lineage"]["base_sha256"], self.base_sha)
        self.assertEqual(a["lineage"]["inherited_training_tokens"], 1000)
        rows = [json.loads(l) for l in (straight / "metrics.jsonl").read_text().splitlines()]
        it_evals = [r for r in rows if r["event"] == "validation_it"]
        en_evals = [r for r in rows if r["event"] == "validation"]
        self.assertEqual([r["step"] for r in it_evals], [0, 3, 6])
        self.assertEqual([r["step"] for r in en_evals], [0, 3, 6])
        self.assertTrue(all(r["full_vocabulary"] and r["bits_per_byte"] > 0 for r in it_evals))
        done = [r for r in rows if r["event"] == "complete"][0]
        self.assertEqual(done["tokens"], 6 * 64)
        self.assertEqual(done["italian_tokens"], 6 * 64)
        self.assertEqual(done["english_replay_tokens"], 0)
        # Step-0 evaluation scores the loaded base weights, not a fresh initialization.
        base = MiniPLE(MiniPLEConfig(**TINY))
        base.load_state_dict(torch.load(self.base, weights_only=False)["model"])
        base.eval()
        dev = np.fromfile(self.data_dir / FILES["dev"], dtype=np.uint16).astype(np.int64)
        x = torch.from_numpy(dev[:64]).view(4, 16)
        y = torch.from_numpy(dev[1:65]).view(4, 16)
        with torch.no_grad():
            self.assertAlmostEqual(base(x, y).item(), it_evals[0]["loss"], places=5)

    def test_adaptation_refuses_wrapping_wrong_base_and_foreign_resume(self):
        with self.assertRaisesRegex(ValueError, "never wrapped"):
            adapt_italian.main(self.adapt_args(self.root / "too_long", "--train-tokens", str(10**9)))
        bad = self.adapt_args(self.root / "bad_sha")
        bad[bad.index("--expected-base-sha256") + 1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            adapt_italian.main(bad)
        with self.assertRaisesRegex(ValueError, "only accepts latest.pt"):
            adapt_italian.main(self.adapt_args(self.root / "foreign", "--resume", str(self.base)))

    def test_replay_schedule_accounting_and_mixture_order(self):
        args = SimpleNamespace(micro_batch=2, seq_len=16, grad_accum=10, train_tokens=3200,
                               decay_fraction=0.2, warmup_tokens=320, replay_pattern="IIIIE",
                               replay_file="stage1_l2.bin", lr=3e-4, muon_lr=4e-4, weight_decay=0.1,
                               beta1=0.9, beta2=0.95, grad_clip=1.0, seed=1337, eval_sequences=4,
                               english_eval_sequences=4, eval_interval=3)
        schedule = adapt_italian.build_schedule(args, {"format": "x"}, {"format": "y"}, torch.float32)
        self.assertEqual(schedule["tokens_per_step"], 320)
        self.assertEqual(schedule["italian_tokens_per_step"], 256)
        self.assertEqual(schedule["english_replay_tokens_per_step"], 64)
        self.assertEqual((schedule["total_steps"], schedule["decay_steps"], schedule["stable_end_step"]), (10, 2, 8))

        class Stub:
            def __init__(self, name):
                self.name, self.calls = name, 0

            def next_batch(self):
                self.calls += 1
                return self.name

            def state_dict(self):
                return {"calls": self.calls}

            def load_state_dict(self, state):
                self.calls = state["calls"]

        mix = adapt_italian.ReplayMixture("IIIIE", {"I": Stub("I"), "E": Stub("E")})
        self.assertEqual("".join(mix.next_batch() for _ in range(10)), "IIIIEIIIIE")
        with self.assertRaises(SystemExit):
            adapt_italian.parse_args(["--data-dir", "x", "--out-dir", "y", "--train-tokens", "1",
                                      "--grad-accum", "10", "--replay-pattern", "IIE"])

    def test_document_permutation_keeps_documents_and_heldout_splits(self):
        script = ROOT / "scripts/permute_italian_train.py"
        outs = [self.root / f"perm{i}" for i in range(3)]
        for out, seed in zip(outs, (1338, 1338, 1339)):
            subprocess.run([sys.executable, str(script), "--source-dir", str(self.data_dir), "--out-dir", str(out),
                            "--seed", str(seed)], check=True, capture_output=True, cwd=ROOT)
        meta = load_italian_metadata(outs[0], verify_hashes=tuple(FILES))
        self.assertEqual(meta["derived_from"]["seed"], 1338)
        bos = meta["bos_token_id"]

        def docs(path):
            t = np.fromfile(path, dtype=np.uint16)
            cuts = np.flatnonzero(t == bos).tolist() + [len(t)]
            return [t[a:b].tobytes() for a, b in zip(cuts[:-1], cuts[1:])]

        source, perm, other = (docs(d / FILES["train"]) for d in (self.data_dir, outs[0], outs[2]))
        self.assertEqual(sorted(source), sorted(perm))
        self.assertNotEqual(source, perm)
        self.assertNotEqual(perm, other)
        self.assertEqual((outs[0] / FILES["train"]).read_bytes(), (outs[1] / FILES["train"]).read_bytes())
        for split in ("dev", "test"):
            self.assertEqual((outs[0] / FILES[split]).read_bytes(), (self.data_dir / FILES[split]).read_bytes())
        with self.assertRaises(subprocess.CalledProcessError):  # refuses a non-empty output directory
            subprocess.run([sys.executable, str(script), "--source-dir", str(self.data_dir), "--out-dir",
                            str(outs[0]), "--seed", "1"], check=True, capture_output=True, cwd=ROOT)


class RowGroupSamplingTests(unittest.TestCase):
    """split_italian.py samples Parquet row groups instead of streaming-shuffling whole files."""

    def setUp(self):
        import split_italian
        self.si = split_italian

    def test_sampling_is_deterministic_without_replacement_and_covers_max_docs(self):
        rows = [[1000] * 7, [1000] * 3 + [250], [], [1000] * 12]
        plan = self.si.campiona_gruppi(rows, max_docs=9000, seed=1337)
        self.assertEqual(plan, self.si.campiona_gruppi(rows, max_docs=9000, seed=1337))
        self.assertNotEqual(plan, self.si.campiona_gruppi(rows, max_docs=9000, seed=1338))
        pairs = [(f, g) for f, groups in plan for g in groups]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(0 <= g < len(rows[f]) for f, g in pairs))
        covered = sum(rows[f][g] for f, g in pairs)
        self.assertGreaterEqual(covered, 9000 * self.si.MARGINE_CAMPIONE)
        self.assertEqual(len({f for f, _ in plan}), len(plan))  # each file opened once
        everything = self.si.campiona_gruppi(rows, max_docs=10**9, seed=0)
        self.assertEqual(sum(len(g) for _, g in everything), sum(len(r) for r in rows))

    def test_buffer_shuffle_is_a_deterministic_permutation(self):
        items = list(range(1000))
        out = list(self.si.mescola_con_buffer(iter(items), 64, __import__("random").Random(7)))
        self.assertEqual(sorted(out), items)
        self.assertNotEqual(out, items)
        self.assertEqual(out, list(self.si.mescola_con_buffer(iter(items), 64, __import__("random").Random(7))))
        self.assertEqual(sorted(self.si.mescola_con_buffer(iter(range(5)), 64, __import__("random").Random(7))),
                         list(range(5)))

    def test_reader_returns_exactly_the_planned_row_groups(self):
        import fsspec
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for f in range(3):
                path = Path(directory) / f"{f}.parquet"
                table = pa.table({"text": [f"f{f}-r{r}" for r in range(40)],
                                  "id": [f"{f}:{r}" for r in range(40)], "unused": list(range(40))})
                pq.write_table(table, path, row_group_size=10)
                paths.append(str(path))
            plan = [(2, [3, 0]), (0, [1])]
            rows = list(self.si.leggi_gruppi_parquet(fsspec.filesystem("file"), paths, plan, ["text", "id"]))
            self.assertEqual([r["id"] for r in rows],
                             [f"2:{r}" for r in range(30, 40)] + [f"2:{r}" for r in range(10)]
                             + [f"0:{r}" for r in range(10, 20)])
            self.assertEqual(set(rows[0]), {"text", "id"})


class ContaminationScanTests(unittest.TestCase):
    def test_planted_benchmark_ngram_is_found_and_clean_text_is_not(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import check_contamination as cc
        item = "La donna ha messo il cappotto perché fuori faceva molto freddo quella mattina di gennaio"
        tokens = cc.words(item)
        self.assertGreaterEqual(len(tokens), cc.N_LONG)
        cc._init({cc.N_LONG: cc.ngrams(tokens, cc.N_LONG), cc.N_SHORT: set()})
        planted = "Titolo.\n" + item.upper().replace(" ", "  ") + "! Fine del documento."
        clean = "La donna ha messo il cappotto. Fuori faceva freddo, ma non quella mattina."
        hits = cc._scan([("planted", planted), ("clean", clean)])
        self.assertEqual([doc for doc, _ in hits], ["planted"])
        self.assertEqual(cc.words("Perché l'università è già: 2026!"), ["perché", "l", "università", "è", "già", "2026"])


class PairedLossNoiseTests(unittest.TestCase):
    def test_per_sequence_losses_average_to_trainer_evaluate(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import paired_loss_noise as pln
        from train import MemmapTokenLoader, evaluate
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stream.bin"
            np.random.default_rng(3).integers(0, 32_768, size=7 * 16 + 5, dtype=np.uint16).tofile(path)
            torch.manual_seed(0)
            model = MiniPLE(MiniPLEConfig(**TINY)).eval()
            device, dtype = torch.device("cpu"), torch.float32
            per_seq = pln.per_sequence_losses(model, path, 7, device, dtype, seq_len=16)
            reference = evaluate(model, MemmapTokenLoader(path, 3, 16, device, seed=0), 7, device, dtype)
            self.assertEqual(per_seq.shape, (7,))
            self.assertAlmostEqual(float(per_seq.mean()), reference, places=5)
            s = pln.summarize({"a": per_seq, "b": per_seq - 0.5})
            self.assertAlmostEqual(s["pairs"]["b - a"]["mean_difference"], -0.5, places=9)
            self.assertAlmostEqual(s["pairs"]["b - a"]["paired_se"], 0.0, places=9)


class AnalysisRuleTests(unittest.TestCase):
    def test_replicate_rule_and_paired_interaction(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import analyze_track_f as an
        vals = {"A": 1.0, "B": 1.03, "C": 1.08, "C2": 1.08 + 0.002 * 2 ** 0.5, "D": 1.04}
        runs = {n: {"italian_dev_ce": {"value": v, "stderr": None},
                    "acc": {"value": v / 2, "stderr": 0.01}} for n, v in vals.items()}
        r = an.replicate_rule(runs)["italian_dev_ce"]
        self.assertAlmostEqual(r["run_sd"], 0.002, places=12)
        self.assertTrue(r["differences"]["B - A"]["exceeds_3_run_sd"])          # 0.03 > 0.006
        self.assertIsNone(r["differences"]["B - A"]["exceeds_2_sampling_se"])
        inter = r["differences"]["(D - A) - (C - B)"]
        self.assertAlmostEqual(inter["difference"], (1.04 - 1.0) - (1.08 - 1.03), places=12)
        self.assertFalse(inter["exceeds_3_run_sd"])                               # 0.01 < 6 SD = 0.012
        acc = an.replicate_rule(runs)["acc"]["differences"]["B - A"]
        self.assertAlmostEqual(acc["sampling_se"], 0.01 * 2 ** 0.5, places=12)
        self.assertFalse(acc["exceeds_2_sampling_se"])                            # 0.015 < 0.028
        seqs = np.linspace(1, 2, 50)
        per = {"A": seqs, "B": seqs + 0.1, "C": seqs + 0.3, "C2": seqs + 0.3, "D": seqs + 0.15}
        p = an.paired({k: v.tolist() for k, v in per.items()})
        self.assertAlmostEqual(p["(D - A) - (C - B)"]["mean"], 0.15 - 0.2, places=12)
        self.assertAlmostEqual(p["(D - A) - (C - B)"]["paired_se"], 0.0, places=12)
        ratios = an.cost_ratios({k: v.tolist() for k, v in per.items()},
                                {k: (3 - v).tolist() for k, v in per.items()}, draws=50, seed=0)
        self.assertAlmostEqual(ratios["replay at 1x LR (A -> B)"]["ratio"], 1.0, places=9)


class PlotReconcileTests(unittest.TestCase):
    def test_resumed_segment_supersedes_replayed_steps(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from plot_adaptation import reconcile
        # Interrupted after step 2170; resumed from the step-2100 checkpoint and logged 2101, 2110, ...
        first = [{"step": s, "seg": 1} for s in (2090, 2100, 2110, 2120, 2130, 2140, 2150, 2160, 2170)]
        second = [{"step": s, "seg": 2} for s in (2101, 2110, 2120, 2130)]
        kept = reconcile(first + second)
        self.assertEqual([r["step"] for r in kept], [2090, 2100, 2101, 2110, 2120, 2130])
        self.assertEqual([r["seg"] for r in kept], [1, 1, 2, 2, 2, 2])
        self.assertEqual(reconcile(first), first)


class PinnedBenchmarkTests(unittest.TestCase):
    def test_unpinned_dataset_is_refused(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import evaluate_italian
        with self.assertRaisesRegex(RuntimeError, "no pinned revision"):
            evaluate_italian.pinned_load_dataset(path="someone/unpinned", name="it")
        with self.assertRaisesRegex(RuntimeError, "requested revision"):
            evaluate_italian.pinned_load_dataset(path="cambridgeltl/xcopa", name="it", revision="main")


if __name__ == "__main__":
    unittest.main()
