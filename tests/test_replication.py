"""Fast integrity and regression tests. All inputs are local."""
import csv
import tempfile
import unittest
from pathlib import Path

from metrics.common import DATA, ROOT, OBS, read
from metrics import qa, long
from tools.replicate import plan


class ReplicationTests(unittest.TestCase):
    def test_short_design(self):
        runs = read(DATA / "runs.csv")
        self.assertEqual(len(set(r["run_id"] for r in runs)), 2270)
        self.assertEqual(sum(int(r["rows"]) for r in runs), 908313)
        self.assertEqual(sum(int(r["table4"]) for r in runs), 124)
        self.assertEqual(sum(int(r["table6"]) for r in runs), 167)
        for r in runs:
            self.assertEqual(int(r["rows"]), int(r["distinct_ids"])+int(r["duplicates"]))
            self.assertEqual(int(r["distinct_ids"])+int(r["missing"]), 400)

    def test_seeds_and_lengths(self):
        cases = [plan(row["run_id"]) for row in read(DATA / "replications.csv")]
        dream = [v for v in cases if v["generator"] == "dreamcoder"]
        self.assertEqual(len(dream), 3)
        self.assertEqual({v["seed_base"] for v in dream}, {131000, 132000})
        self.assertEqual(plan("2327")["parameters"]["max_new_tokens"], 256)
        for cfg in cases:
            self.assertTrue((ROOT / "models/replications" / (cfg["generator"] + ".py")).is_file())

    def test_remasking(self):
        rows = read(ROOT / "results/rq2/table06_remasking.csv")
        self.assertEqual(len(rows), 28)
        x = next(r for r in rows if (r["task"], r["language"], r["model"]) ==
                 ("CMG", "java", "dreamon_v0_7b"))
        self.assertEqual([x[k] for k in ("max_new_tokens", "steps", "entropy_n", "random_n")],
                         ["128", "128", "3", "3"])
        self.assertAlmostEqual(float(x["delta_bleu"]), 0.333135238, places=7)

    def test_long_task_denominators(self):
        with tempfile.TemporaryDirectory() as temp:
            long.build(Path(temp))
            results = read(Path(temp) / "rq4/table08_cusa.csv")
            denom = {r["model"]: (r["n"], r["missing_zero"]) for r in results}
            self.assertEqual(denom["Llama-2-7b-chat-hf"], ("257", "231"))
            self.assertEqual(denom["mercury_edit_2"], ("194", "0"))
            self.assertEqual(len(read(Path(temp) / "rq3/figure07_points.csv")), 40)

    def test_paired_qa(self):
        with tempfile.TemporaryDirectory() as temp:
            qa.build(Path(temp))
            x = read(Path(temp) / "rq5/table13_question_types.csv")
            self.assertEqual([int(r["n"]) for r in x], [77, 51, 67, 64, 259])
            self.assertEqual([x[-1][k] for k in ("improved", "tied", "declined")],
                             ["227", "8", "24"])
            self.assertAlmostEqual(float(x[-1]["direct"]), 29.980695, places=5)
            self.assertAlmostEqual(float(x[-1]["agent"]), 39.220077, places=5)

    def test_invalid_qa(self):
        questions = read(DATA / "swe_qa_pro/questions.csv")
        data = read(OBS / "swe_qa_pro.csv")
        with self.assertRaises(ValueError):
            qa.paired_data(questions, data + [data[0]])
        data[0]["total_score"] = "0"
        with self.assertRaises(ValueError):
            qa.paired_data(questions, data)


if __name__ == "__main__":
    unittest.main()
