# Third-party notices

## Software

The two repository-QA entry points under [models/rq5](models/rq5) are adaptations of the supplied SWE-QA-Pro runners. The upstream [TIGER Lab project](https://github.com/TIGER-AI-Lab/SWE-QA-Pro) distributes its code under the [MIT notice reproduced here](models/rq5/LICENSE.upstream). That notice applies to the upstream component. The historical model registry, individual judge trials and judge program are outside this release.

The optional README scorer uses a separately supplied evaluator from [generate-readme-eval](https://huggingface.co/datasets/patched-codes/generate-readme-eval) at the [recorded revision](metrics/readme/official_source.json). Its code is not bundled. The optional CS scorer depends on the Python package `rouge==1.0.1`.

## Datasets and external results

- [CodeXGLUE](https://github.com/microsoft/CodeXGLUE) supplies the code summarization benchmark.
- [Xue et al., Automated Commit Message Generation With Large Language Models](https://github.com/Pengyu03/LLM-Commit-Message-Generation) describes the commit-message data source and served as the reference for this repository's organization.
- [LongCodeU](https://arxiv.org/abs/2503.04359) supplies the CUSA benchmark.
- [generate-readme-eval](https://huggingface.co/datasets/patched-codes/generate-readme-eval) supplies the README generation task.
- [SWE-QA-Pro](https://arxiv.org/abs/2603.16124) supplies the question-answering benchmark. Claude Sonnet 4.5 values in the [external baseline file](results/observations/external_baseline.csv) are attributed to Table 2 of that study.

This release includes the selected benchmark inputs, transformed code and diffs, reference answers, model responses, numerical observations and source metadata. Underlying projects and benchmark materials retain their respective attribution and license terms. See [input identifiers](datasets/README.md) and [text redactions](datasets/text_redactions.csv). Refer to the respective providers for dataset, source repository, checkpoint, and API terms. No license for third-party texts, model weights or external services is granted by this repository.
