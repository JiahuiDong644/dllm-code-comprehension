"""Cross-check current Table 4 membership, rerun evidence and RQ2 ranking."""
import unittest
from collections import Counter, defaultdict

from metrics.common import DATA, ROOT, read
from tools.records import get_run
from tools.replicate import load_data, plan


class RefreshTests(unittest.TestCase):
    def test_replacement_lineage(self):
        runs = {r["run_id"]: r for r in read(DATA / "runs.csv")}
        ledger = read(DATA / "rq1_replacements.csv")
        self.assertEqual({int(r["run_id"]) for r in ledger}, set(range(2331, 2357)))
        self.assertEqual(len({r["previous_run_id"] for r in ledger}), 26)
        self.assertEqual({i for i, r in runs.items() if r["table4"] == r["sweep"] == r["table6"] == "0"},
                         {r["previous_run_id"] for r in ledger})
        for row in ledger:
            rid, old = row["run_id"], row["previous_run_id"]
            for key in ("task", "language", "model"):
                self.assertEqual(runs[old][key], runs[rid][key])
                self.assertEqual(row[key], runs[rid][key])
            self.assertEqual(get_run(old)["rq"], ["archive"])
            self.assertEqual(runs[rid]["table4"], "1")
            self.assertEqual(runs[rid]["raw_sha256"], row["raw_sha256"])
            doc = get_run(rid)
            self.assertEqual(doc["provenance"]["replaces"], old)
            self.assertEqual(doc["provenance"]["raw_sha256"], row["raw_sha256"])
            self.assertEqual(doc["analyses"], ["table4"])
            cfg = plan(rid)
            self.assertTrue((ROOT / cfg["generator"]).is_file())
            records = load_data(cfg)
            self.assertEqual([r["sample_id"] for r in records], [r["sample_id"] for r in doc["samples"]])
            if cfg["generator_class"]:
                self.assertEqual([s["sample_seed"] for s in doc["samples"]],
                                 [cfg["seed_base"] + i for i in range(1, 401)])
                self.assertTrue(all(s["calls"]["generation"] == 1 for s in doc["samples"]))
            else:
                self.assertEqual(doc["model"], "mercury-edit-2")
                self.assertEqual(doc["sampling_args"], {"max_tokens": 64, "temperature": 0.3})
                self.assertTrue(all("api_request_id" not in s for s in doc["samples"]))

    def test_generation_evidence(self):
        for rid in (2355, 2356):
            doc = get_run(rid)
            self.assertEqual(doc["sampling_args"]["remasking"], "entropy")
            self.assertTrue(all(s["calls"]["transfer"] > 0 for s in doc["samples"]))
        zeros, truncated = Counter(), []
        for rid in range(2337, 2349):
            doc = get_run(rid)
            self.assertEqual(doc["sampling_args"]["alg"], "origin")
            self.assertNotIn("block_length", doc["sampling_args"])
            for s in doc["samples"]:
                if s["input_truncated"]:
                    truncated.append(s["sample_id"])
                if s["status"] == "EMPTY":
                    zeros[doc["task"], doc["language"]] += 1
                    self.assertEqual((s["prediction"].strip(), s["bleu"], s["rouge_l"]), ("", 0, 0))
        self.assertEqual(zeros, {("cmg", "java"): 10, ("cmg", "python"): 5, ("cs", "java"): 7})
        self.assertEqual(truncated, ["cs-java-0224"] * 3)

    def test_selection_matches_settings(self):
        folder = ROOT / "results"
        choices = read(folder / "rq2/selection.csv")
        self.assertEqual(Counter(r["scope"] for r in choices), {"standard": 65, "mixed_steps": 2})
        scores = defaultdict(list)
        for r in read(folder / "rq2/candidate_scores.csv"):
            scores[r["task"], r["model"], r["parameter"]].append(r)
            self.assertAlmostEqual(float(r["composite"]),
                                   (float(r["normalized_bleu"]) + float(r["normalized_rouge_l"])) / 2, 8)
        self.assertEqual(len(scores), len(choices))
        for row in choices:
            key = row["task"], row["model"], row["parameter"]
            self.assertNotEqual(key[1:], ("diffucoder_7b_cpgrpo", "block_length"))
            values = scores[key]
            self.assertEqual(len(values), int(row["options"]))
            self.assertEqual(row["matches"], "1", key)
            self.assertEqual(row["winner"], row["rq1_value"])
            self.assertEqual(row["winner"], max(values, key=lambda x: float(x["composite"]))["value"])
        current = {x["run_id"] for x in read(folder / "rq1/table05_settings.csv")}
        self.assertEqual(current, {i for r in read(folder / "rq1/table04_quality.csv")
                                   for i in r["run_ids"].split()})
