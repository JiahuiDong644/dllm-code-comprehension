# Repository question answering

For offline reproduction, run `python tools/reproduce.py --scope qa --check` from the project root. The packaged observations are the final dimension and total scores. This repository contains no judge implementation, judge credentials, individual judge trials or reconstructed ratings.

The two generation entry points adapt the supplied [Direct](run_direct.py) and [Agent](run_agent.py) runners. They use the external [SWE-QA-Pro evaluation package](https://github.com/TIGER-AI-Lab/SWE-QA-Pro/tree/93ac6a4f3af3fe3f86580f62142f47e97e2cc897/eval). Install that project's evaluation dependencies in an isolated environment and set `SWEQA_EVAL_DIR` to its `eval` directory. The linked revision is a public interface reference. The exact historical runtime and model registry were not present in the supplied materials.

Before running generation, configure your provider and model in your own evaluation registry. The upstream example registry does not include a ready-to-use Mercury 2 entry. The scripts accept a registered name via `--model`. The repository does not infer a private provider configuration from a score file. Check the registered model, context budget, iteration limit and benchmark revision. The study describes a 25-turn, 32K-context Agent setting. The Agent runner expects repository checkouts under `--repo-root` with each folder named after the project component of the slug, at the [specified revision](../../datasets/swe_qa_pro/questions.csv). Run against clean isolated checkouts containing no credentials.

```bash
python models/rq5/run_direct.py --help
python models/rq5/run_agent.py --help
```

The [pairing implementation](../../metrics/qa.py) joins by repository, commit and question digest. There are 260 Direct and 259 Agent records. One Direct-only causal question in `tox-dev/tox` is excluded from paired means. The 260-record Direct mean is 30.0077, while the paired mean is 29.9807. The reason for the absent Agent score is not recorded.

The upstream code notice is in [LICENSE.upstream](LICENSE.upstream). Local adaptations locate the package through the environment and account for differences in dataset and retry arguments.
