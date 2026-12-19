# 论文实验复现说明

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

**复核论文表格**使用仓库里的分数即可。**重算文本指标**需要参考文本和模型回答。**重新运行模型**还需要正确的实验输入、模型权重或接口。输入清单保留项目、版本、稳定 ID 和哈希。扰动后的代码和 diff 未收进 Git，获得相应输入后可用 `python tools/verify_perturbations.py 输入目录或ZIP路径` 核对 1,600 条数据。

RQ5 的 Direct 有 260 条，Agent 有 259 条。两者共有的 259 题用于比较。缺少 Agent 分数的那一题保留在[配对表](../results/rq5/pairs.csv)，没有计为零分。Claude 为引用的外部基线。仓库未附评审程序或推测的逐轮评审结果。

请结合[统计口径](analysis.md)阅读结果。Dream-Coder 的 Python CMG 数据为三次执行、两组种子。CodeLlama 的 Java CMG 按实际完整解码文本评分。原始结果中已经观察到的空白、超时、重复和缺失分开处理。
