# 数据与来源说明

本项目的任务设定与早期对照基线参考自 [Easy-LLM 教学项目](https://github.com/ddkeeper/easy-llm) 与 [Stanford CS336](https://cs336.stanford.edu/)。为保证仓库开源授权清晰，本仓库仅发布原创实现的模型、训练器、分词器、评估脚本与实验记录，不随源码分发上游课程 Notebook、原教学脚本或大体积语料文件。

## 历史基线与兼容说明

- 早期历史基线曲线（`原 5k`、`原 10k`）来自前期在 24.8 万 token 样本集上训练的 37 份历史检查点及本地 SwanLab 日志。
- 本仓库中的 [src/model.py](src/model.py) 提供权重导出/载入转换（`original_state` / `native_state`），确保导出的推理权重可与标准 Decoder-only Transformer 格式互通；若本地同时备有 `ddkeeper/easy-llm` 仓库，还可使用 [src/original_demo.py](src/original_demo.py) 与 [src/verify.py](src/verify.py) 做跨实现数值一致性复核。
- 矩阵优化器（[src/matrix_opt.py](src/matrix_opt.py)）中的 Newton-Schulz 迭代系数与当前 PyTorch 的 Muon 实现口径一致。

## 数据来源与清洗审计

实验语料为 [TinyStories V2 GPT-4](https://huggingface.co/datasets/roneneldan/TinyStories)。扩充训练与验证数组基于 [Easy-LLM data-v1 发布版](https://github.com/ddkeeper/easy-llm/releases/tag/data-v1) 的已分词数组，下载后逐文件核验 SHA-256，并在隔离全部验证/开发/留出故事后生成最终训练集。

| 文件 | SHA-256 |
| --- | --- |
| 原始训练样本 | `a48b034d01d09ba366fc334dbac26f241ff2e96dfdbe998dded6bcfb449a0cd2` |
| 原始验证样本 | `f0343f2dc92def59e2171fb19fd645bf8089231cf91c379eb9c180350c6873f7` |
| 发布版原始训练数组 | `6fd418199b7bf6b1b3bd8577e2c728e11db7835b9a7de37e0fbbeff4ae4e25cd` |
| 发布版原始验证数组 | `93583075aa18b82419d457c0b2e8021800a60e7c974e1ecf3050443606b31922` |
| 最终清理训练数组（`data/clean.npy`） | `bd9734e35e4ae2e0718b93bd3ccfd3ab264eea15ae9cbb530af25c3b0c457046` |

- **训练集清洗**：最终训练数组含 **525,947,987** 个 token（2,717,476 篇故事），统一故事结束符为 ID `256`（`<|end_of_text|>`）。处理过程剔除了 205 个空段、1 个异常片段、1 篇重复故事及末尾 134 个未结束 token；经故事内连续 64 token 子串查重后，又从训练集剔除 6 篇与评估集重合的故事。
- **评估集划分**：原验证样本含 247,826 个 token（计分 247,825 次）；开发集（`dev.npy`）与独立留出集（`test.npy`）分别计分 479,359 次和 4,350,136 次。所有评估只跳过文件首 token（无上下文），不剔除短窗口、标点、结束符或低频词。

## 实测运行环境

- **硬件与系统**：Windows 11，NVIDIA GeForce RTX 5060 Laptop GPU（NVML 可见显存 8,151 MiB）。
- **软件版本**：主训练使用 Python 3.14.7、PyTorch 2.11.0+cu128、NumPy 2.5.3；代码兼容 Python 3.11+ 与 PyTorch 2.5+。
- **离线原则**：训练样本与模型权重均在本地处理，日常评估、推理与复训均不访问外部网络；公开链接仅用于追溯数据来源或显式执行 [src/rebuild.py](src/rebuild.py) `--download` 重建语料。
