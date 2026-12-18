# 本地验收与复训指南

## 1 · 快速上手与校验

1. 按 [README.md](../README.md) 安装环境（Windows GPU 用户请先安装 CUDA 版 PyTorch）。从 [Release v1.0.0](https://github.com/zty-byte/EasyLLM-From-Scratch/releases/tag/v1.0.0) 下载 `easyllm-models.zip` 并解压到仓库根目录即可体验模型生成；如需全量指标复测或复训，可按 [manifests/README.md](../manifests/README.md) 通过 `src/rebuild.py` 重建 `data/` 数组。Windows 环境配置完成后也可直接双击 `Start.cmd`（优先使用 `.venv`，其次使用已激活环境或 `PATH` 中的 Python）。
2. 进入交互模式后直接回车可试用蓝钥匙故事示例，也可输入任意英文开头续写；每次输入重置 KV Cache，随机种子从 42 递增，输入 `/q` 退出。
3. 先用 `verify` 校验解压后的附件，用 `check` 运行离线单测（`check` 不依赖任何附件）：

~~~bash
python easyllm.py check
python easyllm.py verify --assets models
python easyllm.py play --prompt "Once upon a time, a little fox found a blue key." --max-new 180
~~~

准备好本地 `data/` 数组后，可复测完整验证集指标：

~~~bash
python easyllm.py verify
python easyllm.py eval --model D1 --length 64
python easyllm.py eval --model D1 --length 512
~~~

校验通过时，D1 两个固定窗口的验证损失应分别接近 `1.53568` 与 `1.15481`（不同硬件存在微小浮点差异）。无 CUDA 时可加 `--device cpu` 运行，完整复测耗时会更长。

> 可选跨实现校验：若本地同时保留了上游 `ddkeeper/easy-llm` 目录，也可执行 `python src/original_demo.py /path/to/easy-llm weights/D1.pt --length 64` 直接用原课程 `TransformerLM` 加载并核对导出的权重。

## 2 · 核心代码阅读顺序

| 问题 | 从哪里读 | 建议验证 |
| --- | --- | --- |
| BPE 词元编解码如何实现 | [src/bpe_tokenizer.py](../src/bpe_tokenizer.py) | 对英文提示及 `<|end_of_text|>` 编码再解码，核对 ID 256 |
| Decoder-only Transformer 与权重互通 | [src/model.py](../src/model.py) | 修改输入后半段，验证前半段 logits 严格不变 |
| KV Cache 与 CUDA Graph 增量解码 | [src/kv_cache.py](../src/kv_cache.py)、[src/generate.py](../src/generate.py) | 跟踪 `prefill` / `step` 中单 token Q、K、V 形状与掩码 |
| 训练流、EMA、蒸馏与暂停恢复 | [src/train.py](../src/train.py)、[src/replay.py](../src/replay.py) | 查看无重叠分块偏移、AdamW/EMA 状态与 `resume.pt` 恢复逻辑 |
| 可选 CUDA 融合算子 | [src/ops.cu](../src/ops.cu)、[src/fast_ops.py](../src/fast_ops.py) | 运行 `python src/check_ops.py` 核对数值误差（仅 Windows CUDA） |

## 3 · 训练、暂停与续训

~~~bash
python easyllm.py train --model S0 --name local_smoke --steps 12
python easyllm.py train --model S1 --name local_student
python easyllm.py train --model S2 --name local_distilled
~~~

- 第一条仅跑 12 步用于冒烟验证；其余两条为完整复训，建议逐条运行，不要同时启动多个训练进程。
- 默认开启 `--portable` 便携模式（标准 PyTorch 算子 + 梯度累积），以控制显存占用并兼容跨平台；在 Windows + 匹配 CUDA/NVRTC 环境下可加 `--native` 启用原实验的融合算子与 CUDA Graph 加速。
- `S2` 蒸馏训练依赖 `weights/D1.pt` 作为冻结教师，`easyllm.py` 会自动指定路径。
- **协作暂停与续训**：训练期间在仓库根目录创建空文件 `runs/PAUSE`（Linux/macOS 可用 `touch runs/PAUSE`，PowerShell 可用 `New-Item -ItemType File runs/PAUSE`）。训练器每 20 步检查一次，保存包含优化器、随机数与 EMA 状态的 `resume.pt` 后安全退出；移走 `runs/PAUSE` 后在原命令后追加 `--resume` 即可继续。已完成并生成 `done.json` 的实验不应重复续训。

## 4 · 完整留出集复核

~~~bash
python easyllm.py eval --model S2 --split test
python src/final_review.py --weights weights --out analysis/replication
~~~

第二条会依次在开发集、原验证样本和独立留出集上完整复算单模型与概率集成指标，耗时较长。留出集仅用于最终复核，若基于其分数继续调参，请更换新的未见测试集。
