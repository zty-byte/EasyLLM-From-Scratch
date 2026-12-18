# EasyLLM-From-Scratch · 从零训练 Decoder-only Transformer

[![CI](https://github.com/zty-byte/EasyLLM-From-Scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/zty-byte/EasyLLM-From-Scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](#安装与快速验证)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](#安装与快速验证)

基于 PyTorch 与 TinyStories 从零实现 Decoder-only Transformer（RMSNorm、RoPE、因果多头注意力、SwiGLU、权重共享、EMA、在线知识蒸馏、KV Cache 与 CUDA Graph 推理），在单张 **8 GB RTX 5060 Laptop** 上完成从 2.94M 基线到 42.49M 主模型及 7.38M 蒸馏轻量模型的全流程训练与严格留出集评测。

[在线交互曲线](https://zty-byte.github.io/EasyLLM-From-Scratch/) · [实验总复盘](reports/experiment-summary.md) · [验收与复训指南](reports/usage-guide.md) · [数据与来源说明](DATA_SOURCES.md) · [模型与数据附件清单](manifests/README.md)

![实验总览：扩大数据消除过拟合、D1 训练曲线与模型对比](docs/assets/experiment-overview.png)

> 交互式曲线页面也可在克隆仓库后直接用本地浏览器打开 [docs/index.html](docs/index.html) 离线查看。

## 安装与快速验证

使用 **Python 3.11+**。下面的最小演示与离线单元测试只需 CPU，无需下载任何模型权重或数据集。

**仅 CPU 运行（跨平台）：**

~~~bash
python -m pip install -r requirements.txt
python scripts/tiny_demo.py
python easyllm.py check
~~~

**Windows + NVIDIA GPU（启用 CUDA 训练与推理）：**

> Windows 上直接 `pip install torch` 默认会安装 CPU 版 PyTorch，请先按显卡驱动安装对应 CUDA 版本（示例为 CUDA 12.8）：

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.5"
python -m pip install "numpy>=1.26" "regex>=2024.5.15"
python easyllm.py check
~~~

- [scripts/tiny_demo.py](scripts/tiny_demo.py)：用几句英文在 CPU 上训练一个 2 层字符级小模型，打印训练损失并从前缀 `"A fox"` 续写，用来 10 秒内验证前向/反向与贪心解码链路。
- `python easyllm.py check`：运行协议校验（[tests/test_protocol.py](tests/test_protocol.py)）与核心单元测试（[tests/test_core.py](tests/test_core.py)），覆盖因果性、梯度、权重导出/重载、RoPE 等价性、KV Cache 增量/滑窗以及 BPE 编解码。

## 核心实现链路

1. **分词**（[src/bpe_tokenizer.py](src/bpe_tokenizer.py)）：字节级 BPE 编解码器，支持 10,000 词表与 `<|end_of_text|>`（ID 256）特殊标记。
2. **模型结构**（[src/model.py](src/model.py)）：`LanguageModel` 实现 RMSNorm、RoPE 旋转位置编码、因果多头注意力、SwiGLU 前馈网络、输入/输出权重共享，以及与原教学检查点格式互通的权重转换。
3. **训练与蒸馏**（[src/train.py](src/train.py)、[src/matrix_opt.py](src/matrix_opt.py)、[src/ops.cu](src/ops.cu)）：支持无重叠随机偏移分块流、梯度累积便携模式、EMA 权重平均、冻结教师在线知识蒸馏、可协作暂停/续训（`runs/PAUSE`），以及 Windows CUDA 下基于 NVRTC 的可选融合算子（[src/fast_ops.py](src/fast_ops.py)）。
4. **评估与生成**（[src/evaluate.py](src/evaluate.py)、[src/kv_cache.py](src/kv_cache.py)、[src/generate.py](src/generate.py)、[src/ensemble.py](src/ensemble.py)）：提供固定窗口、滑动窗口、按故事重启等精确 FP32 交叉熵评测，以及支持 KV Cache 与 CUDA Graph 回放的离线采样。

## 核心实验结果

### 训练中验证的两个问题

- **模型能学得更好吗？** 早期小样本基线检查点的最佳 64 窗口验证损失为 **3.38470**。通过清洗并扩充训练语料至 5.26 亿 token、查重隔离验证/留出集、扩大模型容量并引入 EMA 后，主模型 **D1** 降至 **1.53568**（下降 **54.6%**）。由于多项因素同时变化，不将收益归因于单一改动；最初低于 1.0 的目标在固定 64 窗口 BPE 口径下仍未达到。
- **更小的模型能保留多少效果？** **S1** 与 **S2** 结构完全相同（6 层、256 维、7.38M 参数）。**S2** 以冻结的 D1 为教师，按 `55% 教师软标签 + 45% 真实标签` 在线蒸馏，在 435 万 token 独立留出集上损失从 1.74765 降至 **1.70322**（降幅约 2.54%），适合轻量部署。

### 统一评测指标

所有主指标使用 10,000 词元 BPE、固定 64 token 窗口、FP32（关闭 TF32）自然对数交叉熵，越低越好。验证集计分 247,825 次，独立留出集计分 4,350,136 次。

| 模型 | 参数量 | 验证损失 (64) | 留出损失 (64) | 验证损失 (512) | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| 早期基线最佳 | 2.94M | 3.38470 | — | — | 小样本历史基线 |
| S0 | 2.94M | 2.01215 | 2.02348 | — | 同规模全量复训 |
| S1 | 7.38M | 1.73815 | 1.74765 | 1.38092 | 蒸馏对照 |
| S2 | 7.38M | 1.69450 | 1.70322 | 1.33371 | 轻量生成 |
| **D1** | **42.49M** | **1.53568** | **1.54261** | **1.15481** | **默认生成与蒸馏教师** |
| 概率集成 | 多模型 | 1.52928 | 1.53591 | — | 离线打分 |

- D1 在 512 滑动窗口（步长 64）与按故事边界重启口径下的验证损失分别为 **1.09348** 和 **1.09492**；字节级模型 X1 使用字节计分单位，与 BPE 口径分开报告。
- 详细记录：[验证集结果](analysis/final/valid_sample.json) · [独立留出集结果](analysis/final/test.json) · [实验汇总 CSV](reports/summary.csv) · [训练曲线 CSV](reports/curves.csv) · [首轮训练归档 PDF](reports/archive-round1-report.pdf)（历史归档，最终结论以 [实验总复盘](reports/experiment-summary.md) 为准）。

## 使用训练好的模型续写故事

> 源码仓库不包含大体积权重文件。请从 [Release v1.0.0](https://github.com/zty-byte/EasyLLM-From-Scratch/releases/tag/v1.0.0) 下载 **`easyllm-models.zip`**（约 260 MB，含 `weights/*.pt`、`weights/pairs.npz` 和 `tokenizer/`），直接解压到仓库根目录（校验清单见 [manifests/README.md](manifests/README.md)）。

~~~bash
python easyllm.py verify --assets models
python easyllm.py play --prompt "Once upon a time, a little fox found a blue key." --max-new 80
python easyllm.py play --model S2 --device cpu
~~~

> Once upon a time, a little fox found a blue key. The fox was very happy. He wanted to find what the key could open. He walked and walked until he saw a big door.

以上节选自 [D1 生成样例](analysis/story.json)。模型仅在英文儿童故事语料上训练，用于故事续写演示，不保证事实问答或算术推理正确。Windows 用户配置环境后也可直接双击 [Start.cmd](Start.cmd) 进入交互模式。

### 复测与复训（可选）

为控制 Release 体积，约 1.6 GB 的已分词数据集未直接托管在 GitHub Releases。如需复测全量指标或从头复训，可参考 [manifests/README.md](manifests/README.md) 通过 [src/rebuild.py](src/rebuild.py) 从公开数据源重建清洗后的 `data/` 数组，随后运行：

~~~bash
python easyllm.py verify
python easyllm.py eval --model D1 --length 64
python easyllm.py train --model S0 --name local_smoke --steps 12
~~~

最后一条仅运行 12 步用于冒烟检查。完整训练、显存受限时的便携模式以及暂停/恢复流程见 [验收与复训指南](reports/usage-guide.md)。

## 仓库目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| [easyllm.py](easyllm.py) / [Start.cmd](Start.cmd) | 统一命令行入口（`play` / `eval` / `train` / `verify` / `check`）与 Windows 快捷启动脚本 |
| `src/` | 原创核心代码：模型（`model.py`）、训练与蒸馏（`train.py`）、KV Cache（`kv_cache.py`）、BPE 分词（`bpe_tokenizer.py`）、评测与集成（`evaluate.py` / `ensemble.py`）、可选 CUDA 融合算子（`ops.cu` / `fast_ops.py`）及数据审计脚本 |
| `scripts/` | 零依赖最小 CPU 演示（[scripts/tiny_demo.py](scripts/tiny_demo.py)） |
| `tests/` | 离线 CPU 协议测试与核心单元测试（`tests/integration/` 为需要本地数据的集成测试） |
| `logs/` & `analysis/` | 18 组对照实验的配置、训练曲线日志与冻结评测记录 |
| `reports/` & `docs/` | 实验复盘文档、CSV 数据、报告生成脚本，以及可直接托管到 GitHub Pages 的交互曲线页面（[docs/index.html](docs/index.html)） |
| `manifests/` & `weights/` | Release 附件 SHA-256 校验清单与概率集成配置（[weights/blend64.json](weights/blend64.json)） |

## 致谢、数据来源与许可

- 本项目的学习路线与实验基线受 [Easy-LLM](https://github.com/ddkeeper/easy-llm) 与 [Stanford CS336](https://cs336.stanford.edu/) 启发，训练语料来源于 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)（扩充训练数组来自 [Easy-LLM data-v1](https://github.com/ddkeeper/easy-llm/releases/tag/data-v1)，详情与文件哈希见 [DATA_SOURCES.md](DATA_SOURCES.md)）。
- 为保证授权清晰，本仓库仅包含项目原创代码、测试、实验日志与分析文档，不包含上游课程 Notebook 或原始教学脚本。数据处理、训练优化、蒸馏、评测与文档整理过程中有 AI 编程助手协助。
- 本仓库原创代码与文档采用 [MIT License](LICENSE) 开源。
