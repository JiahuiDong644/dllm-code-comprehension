# 论文实验复现说明

## 查看每条模型回答和分数

[运行文件总索引](../results/json_index.csv)收录 2,372 份 JSON，共 913,591 行观测。计数含重复执行、不同评分版本和明确记录的缺失项。用下表按任务浏览，点击运行编号打开文件。

| 研究问题 | 逐条记录 | 主要字段 |
|---|---|---|
| RQ1 | [模型与语言](../results/rq1/json/README.md) · [CodeLlama 示例](../results/rq1/json/cmg/java/codellama_7b_instruct_hf/quality__2327.json) | 回答、参考答案、BLEU、ROUGE-L、状态 |
| RQ2 | [参数扫描与表 6](../results/rq2/json/README.md) | 实际参数、每轮回答与分数 |
| RQ3 | [效率实验](../results/rq3/json/README.md) | 每个函数的回答、token 数、耗时、吞吐率与 TFLOPs |
| RQ4 | [CUSA 和 README](../results/rq4/json/README.md) | 清洗前后回答、文本指标、辅助指标和排版统计 |
| RQ5 | [Direct 与 Agent](../results/rq5/json/README.md) | 回答、五维分数、总分与配对状态 |

同一输入保存在 [datasets](../datasets/README.md) 下，通过 `sample_id` 和结果文件关联。30 次执行同时用于 RQ1 和 RQ2，两个索引链接到同一文件。长任务代码中疑似凭据的部分已遮盖，[清单](../datasets/text_redactions.csv)列出 17 条 CUSA 和 1 条 README 输入。短任务的全部 1,600 条扰动输入、所有参考答案和回答都保留原文。

在仓库根目录用第一条命令查看一条完整记录，第二条命令可将整轮输入、参考答案、模型回答和指标合并导出。

```bash
python tools/records.py --run 2327 --sample cmg-java-0001
python tools/records.py --run 2328 --out build/run2328.json
python tools/records.py --check
```

## 复算与核验

在仓库根目录运行以下命令。离线复算只需要 Python 3.10 或更高版本。

```bash
python tools/verify.py
python tools/reproduce.py --check
python -m unittest discover -s tests -v
```

`--check` 从逐样本分数计算 18 张表并逐项比对。另存结果请使用 `python tools/reproduce.py --out build/tables`。输出目录需要是新目录。

| 研究问题 | 结果入口 |
|---|---|
| RQ1 代码摘要与提交信息生成 | [表 4](../results/rq1/table04_quality.csv) · [实际参数](../results/rq1/table05_settings.csv) |
| RQ2 参数与重掩码 | [参数扫描](../results/rq2/sweeps.csv) · [表 6](../results/rq2/table06_remasking.csv) |
| RQ3 效率 | [表 7](../results/rq3/table07_efficiency.csv) |
| RQ4 长上下文 | [CUSA与 README](../results/rq4) |
| RQ5 仓库级问答 | [表 12](../results/rq5/table12_scores.csv) · [表 13](../results/rq5/table13_question_types.csv) |

**复核论文表格**使用仓库里的分数即可。**重算文本指标**需要参考文本和模型回答。**重新运行模型**还需要正确的实验输入、模型权重或接口。输入清单保留项目、版本、稳定 ID 和哈希。安装 `requirements-score.txt` 中的依赖后，可直接执行 `python tools/rescore_text.py --runs 2327` 核验该轮每条 BLEU、ROUGE-L 及整轮均值。

RQ5 的 Direct 有 260 条，Agent 有 259 条。两者共有的 259 题用于比较。缺少 Agent 分数的那一题保留在[配对表](../results/rq5/pairs.csv)，没有计为零分。Claude 为引用的外部基线。仓库未附评审程序或推测的逐轮评审结果。

请结合[统计口径](analysis.md)阅读结果。Dream-Coder 的 Python CMG 数据为三次执行、两组种子。CodeLlama 的 Java CMG 按实际完整解码文本评分。原始结果中已经观察到的空白、超时、重复和缺失分开处理。
