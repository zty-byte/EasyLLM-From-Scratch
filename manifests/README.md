# 模型与数据附件清单

模型权重文件随 [Release v1.0.0](https://github.com/zty-byte/EasyLLM-From-Scratch/releases/tag/v1.0.0) 与源码分开分发，下载后请直接解压到仓库根目录（保留包内目录层级，不要多套一层文件夹）。仅运行单元测试或 `scripts/tiny_demo.py` 时不需要任何附件。

| 附件 / 资产组 | 包含内容 | 获取方式与用途 |
| --- | --- | --- |
| `easyllm-models.zip`（~260 MB） | [8 个文件](models.sha256)：`weights/` 下的 D1、S0、S1、S2、X1、二元统计 `pairs.npz`，以及 `tokenizer/` 下的 BPE 词表与合并表 | 从 [Release v1.0.0](https://github.com/zty-byte/EasyLLM-From-Scratch/releases/tag/v1.0.0) 下载，用于离线文本生成与教师蒸馏 |
| 数据数组（`data/`） | [11 个文件](data.sha256)：清洗后的训练、验证、开发、留出数组及基线逐词损失 | 体积较大（未压缩 ~1.6 GB），未随 GitHub Release 托管；需要复测或复训时可按下方步骤从公开语料重建 |

概率集成配置文件 [weights/blend64.json](../weights/blend64.json) 随源码保存在仓库中。数据来源与去重细节见 [DATA_SOURCES.md](../DATA_SOURCES.md)。原生融合算子（`--native`）依赖 Windows CUDA + NVRTC（Ampere 及以上架构）；其余平台可直接使用默认便携模式。

## 校验模型附件

~~~bash
python easyllm.py verify --assets models
~~~

如提示缺失文件，请检查解压时是否多出了一层嵌套目录。若本地也准备了完整数据文件，可运行 `python easyllm.py verify` 一次性核对模型与数据两组哈希。请仅加载来自可信 Release 的权重文件。

## 从公开数据重建训练集（可选）

如需复测或从头复训，可准备好原始样本文件（`data/TinyStories-sample/`）以及 `easyllm-models.zip` 中的 `tokenizer/vocab.json`，再显式启用 `--download` 从公开的 `Easy-LLM data-v1` 发布版重建清洗后的训练与评估数组：

~~~bash
python src/rebuild.py . --download --out data
~~~

字节级对照数组（用于 `X1`）可通过 `python src/byte_data.py .` 生成。
