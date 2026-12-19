"""RQ5. Evaluate stored final scores on the intersection of the two modes."""
import hashlib
import json
from collections import Counter
from statistics import mean

from .common import DATA, OBS, read, require, write

FIELDS = ["correctness", "completeness", "relevance", "clarity", "reasoning", "total_score"]
KINDS = ["Where", "What", "How", "Why"]


def question_id(item):
    raw = json.dumps([item["repo"], item["commit_id"], item["question"]],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def paired_data(index, observations):
    questions = {r["question_id"]: r for r in index}
    require(len(index) == len(questions), "Duplicate question IDs")
    modes = {"direct": {}, "agent": {}}
    for row in observations:
        key, mode = row["question_id"], row["mode"]
        require(key in questions and mode in modes, "Unknown question or mode")
        require(key not in modes[mode], f"Duplicate {mode} answer {key}")
        values = [int(row[k]) for k in FIELDS]
        require(all(1 <= x <= 10 for x in values[:-1]) and sum(values[:-1]) == values[-1],
                f"Inconsistent score for {key}")
        modes[mode][key] = values
    common = modes["agent"].keys() & modes["direct"].keys()
    require(common == {k for k, r in questions.items() if r["paired"] == "1"},
            "Paired allocation disagrees with the question manifest")
    return questions, modes, sorted(common)


def build(out):
    questions, modes, paired = paired_data(read(DATA / "swe_qa_pro/questions.csv"),
                                           read(OBS / "swe_qa_pro.csv"))
    require((len(questions), len(modes["direct"]), len(modes["agent"]), len(paired)) ==
            (260, 260, 259, 259), "Unexpected RQ5 coverage")
    scores = [["Mercury 2", mode, "paired", len(paired),
               *[mean(values[q][i] for q in paired) for i in range(len(FIELDS))]]
              for mode, values in modes.items()]
    for row in read(OBS / "external_baseline.csv"):
        scores.append([row["model"], row["mode"], "external", None,
                       *[float(row[k]) for k in FIELDS]])
    write(out, "rq5/table12_scores.csv", "model mode source pairs " + " ".join(FIELDS), scores)
    a, b = modes["agent"], modes["direct"]
    groups = []
    for kind in [*KINDS, "All"]:
        keys = [q for q in paired if kind == "All" or questions[q]["question_type"] == kind]
        direct = mean(b[q][-1] for q in keys)
        agent = mean(a[q][-1] for q in keys)
        counts = Counter((a[q][-1] > b[q][-1]) - (a[q][-1] < b[q][-1]) for q in keys)
        groups.append([kind, len(keys), direct, agent, agent-direct,
                       counts[1], counts[0], counts[-1]])
    require(sum(g[1] for g in groups[:-1]) == len(paired), "Unclassified question")
    write(out, "rq5/table13_question_types.csv",
          "question_type n direct agent agent_minus_direct improved tied declined", groups)
    write(out, "rq5/pairs.csv", "question_id question_type direct agent delta status",
          [[q, r["question_type"], b[q][-1], a[q][-1] if q in a else None,
            a[q][-1]-b[q][-1] if q in a else None, "paired" if q in a else "direct_only"]
           for q, r in sorted(questions.items())])
