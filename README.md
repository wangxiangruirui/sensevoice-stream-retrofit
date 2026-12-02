# 分支说明：prefix beam + 外挂 LM / 离线模型蒸馏

本分支包含 v2 动态块改造之后**两次尝试的代码与配置**。不含权重、语料、日志与内部报告。

基线来自 `main` 分支：v2 动态块模型（`block_bidirectional`、k=3、C=5..16 动态抽档、12 epoch / 26,364 步、有效批量 128）。

---

## attempt 1：CTC prefix beam + 外部 trigram LM

**动机**：v2 冻结模型在 960 ms 档 dev-other 还差 7.7% 相对降幅才到「相对离线 <=20%」目标线，想用解码侧手段补上，而不动模型。

### 文件

| 文件 | 作用 |
|---|---|
| `prefix-lm/word_ngram.py` | 词级 trigram LM 的存储与查询（含回退） |
| `prefix-lm/train_word_ngram.py` | 从 281,241 条 LibriSpeech 训练文本统计词 trigram |
| `prefix-lm/ctc_prefix_beam.py` | CTC prefix beam search：blank/nonblank 两态、跨块 beam、N-best |
| `prefix-lm/prefix_lm_eval.py` | 评测入口：greedy / beam / LM shallow fusion / N-best oracle coverage |
| `prefix-lm/prefix_lm_gate.py` | 首轮 gate 版本 |
| `prefix-lm/run_*.sh` | 提交与诊断脚本 |
| `prefix-lm/dev_summary.json`、`diag_summary.json` | dev gate 结果 |

### 结果（dev gate，LM shallow fusion 权重 0.2）

| 子集 | 档位 | greedy | beam（无 LM） | beam + LM | N-best oracle coverage |
|---|---:|---:|---:|---:|---:|
| dev-clean | 300 ms | 5.526 | 5.500 | 6.147 | 0.6475 |
| dev-clean | 660 ms | 4.439 | 4.439 | 4.931 | 0.7100 |
| dev-clean | 960 ms | 4.141 | 4.102 | 4.555 | 0.7275 |
| dev-other | 300 ms | 15.776 | 15.733 | 16.156 | 0.3775 |
| dev-other | 660 ms | 11.515 | 11.500 | 12.157 | 0.4775 |
| dev-other | 960 ms | 10.887 | 10.902 | 11.340 | 0.4975 |

数值以 `prefix-lm/dev_summary.json` 为准；这是 gate 口径，与完整 dev 评测（v2 最终权重 7.628）**不能直接比较**。

### 结论：这条线没有收益

1. **beam 相对 greedy 几乎没有提升**（最大 0.039 点，dev-other@300 甚至持平），说明错误不是解码贪心造成的。
2. **加 LM 反而变差** 0.4-0.65 点——trigram 的覆盖与领域匹配不足以补偿它的偏差。
3. **N-best oracle coverage 只有 0.38-0.73**，dev-other@300 仅 0.3775：beam 的候选里经常根本没有正确答案。这意味着**上限不在解码侧**。

要真正降 WER，得回到声学模型侧。

---

## attempt 2：离线模型蒸馏（teacher -> streaming student）

**动机**：用整句全上下文（offline / 整句掩码）作为 teacher，把它的 CTC 后验蒸馏给流式块训练的 student，缓解小块带来的上下文损失。

### 文件

| 文件 | 作用 |
|---|---|
| `distill/train_ctc_distill.py` | CTC 蒸馏训练脚本（teacher 整句掩码前向 + student 流式块） |
| `distill/p2_distill_eval.yaml` | 蒸馏后评测配置（`block_bidirectional`、k=3） |
| `distill/run_p2_distill_smoke.sh` | 冒烟 |
| `distill/run_p2_distill_enhanced.sh` | 增强版训练入口 |
| `distill/run_p2_distill_8gpu.sh` | 8 卡提交脚本 |
| `distill/run_p2_eval_8gpu.sh` | 8 卡评测提交脚本 |
| `distill/config.snapshot.json` | 那次评测运行的实际配置快照 |

### 状态：**尚无训练后的结果**

- 代码、smoke、提交脚本已就位；
- `p2_distill_eval` 目前只跑过一次**初值评测**（`step 0`，未训练），L2 六格均值 **9.161**
  （dev-clean 6.42 / 5.31 / 5.34，dev-other 14.61 / 11.90 / 11.38）；
- 作为对照，v2 动态块基线是 **7.628**，所以 9.161 是「未蒸馏的学生」起点，不是蒸馏效果。

---

## 复现要点

1. 镜像：`torch2.11.0-cu128`（Python 3.11.14 / torch 2.11.0 / A10）
2. 训练必须 `torchrun --nproc_per_node=<N>` 启动，裸 `python` 只吃 1 张卡，有效批量会从 128 掉到 32
3. 有效批量恒等式：`batch_size(8) x grad_accum x GPU 数 = 128`
4. 该集群提交限制：每 GPU <= 8 核 / <= 32G（4 卡即 `-c 32 -m 128G`）
5. 4 卡请求会被路由到小作业子队列（易被饿死），8 卡请求进主队列

## 不在本分支

- 权重（`*.pt`）、语料、日志、逐句预测（`*.jsonl`）
- 内部状态与协调文档
- 推理缓存优化与单流延迟评测脚本（需要可另开分支）