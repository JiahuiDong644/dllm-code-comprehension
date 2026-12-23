"""Examples covering joins, alternate versions and explicit exclusions."""
import unittest
from collections import Counter

from tools import records
from metrics.common import DATA, read


class RecordTests(unittest.TestCase):
    def test_unique_files_and_shared_runs(self):
        rows = records.index()
        self.assertEqual(len(rows), 2398)
        self.assertEqual(len(set(r["path"] for r in rows)), 2398)
        self.assertEqual(sum(int(r["rows"]) for r in rows), 923991)
        self.assertEqual(sum(r["rq"] == "rq1 rq2" for r in rows), 30)
        self.assertEqual(records.get_run(2325)["rq"], ["rq1", "rq2"])

    def test_example(self):
        doc = records.get_run(2327)
        item, = records.joined(doc, "cmg-java-0001")
        self.assertTrue(item["input"] and item["reference"] and item["prediction"])
        self.assertEqual(item["output_token_count"], 256)
        self.assertEqual(doc["parameters"]["max_new_tokens"], 256)
        self.assertAlmostEqual(doc["mean"]["bleu"], 5.23, places=2)

    def test_author_correction_preserves_source_and_observations(self):
        runs = {r["run_id"]: r for r in read(DATA / "runs.csv")}
        corrections = records.parameter_corrections()
        self.assertEqual(set(corrections), {"141", "142"})
        for rid in corrections:
            doc = records.get_run(rid)
            self.assertEqual(doc["parameters"]["remasking"], "entropy")
            self.assertEqual(doc["archived_parameters"]["remasking"], "random")
            records.check_parameter_provenance(doc, runs[rid], corrections[rid])
            doc["samples"][0]["prediction"] += " changed"
            with self.assertRaises(ValueError):
                records.check_parameter_provenance(doc, runs[rid], corrections[rid])

    def test_duplicate_and_blank(self):
        samples = records.get_run(35)["samples"]
        self.assertEqual(len(samples), 411)
        self.assertEqual(len({(x["sample_id"], x["occurrence"]) for x in samples}), 411)
        blanks = [x for run in (2328, 2329, 2330) for x in records.get_run(run)["samples"]
                  if x["status"] == "EMPTY"]
        self.assertEqual(len(blanks), 10)
        self.assertTrue(all(x["bleu"] == x["rouge_l"] == 0 for x in blanks))

    def test_cusa_zero_and_uncovered(self):
        for model, status, number, score in [
            ("Llama-2-7b-chat-hf", "missing_zero", 231, 0.0),
            ("mercury_edit_2", "uncovered", 63, None),
        ]:
            file = records.load(f"results/rq4/json/cusa/{model}/cleaned.json")
            subset = [x for x in file["samples"] if x["status"] == status]
            self.assertEqual(len(subset), number)
            self.assertTrue(all(x["prediction"] is None and x["bleu"] == x["rouge_l"] == score
                                for x in subset))

    def test_repo_qa(self):
        direct = records.load("results/rq5/json/mercury-2/direct.json")
        self.assertEqual(Counter(x["paired"] for x in direct["samples"]), {True: 259, False: 1})
        first = next(records.joined(direct))
        self.assertTrue(first["input"] and first["reference"] and first["prediction"])
        self.assertEqual(sum(first[k] for k in records.FIELDS[:-1]), first["total_score"])


if __name__ == "__main__":
    unittest.main()

