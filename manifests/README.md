# 模型与数据附件清单

模型权重与训练/评估数据体积较大，随 [GitHub Releases](https://github.com/zty-byte/EasyLLM-From-Scratch/releases) 与源码分开分发。请下载同一版本的配套附件并直接解压到仓库根目录（保留包内目录层级，不要多套一层文件夹）。仅运行单元测试或 `scripts/tiny_demo.py` 时不需要任何附件。

| 附件 | 包含内容 | 适用范围 |
| --- | --- | --- |
| `easyllm-models.zip` | [8 个文件](models.sha256)：`weights/` 下的 D1、S0、S1、S2、X1、二元统计 `pairs.npz`，以及 `tokenizer/` 下的 BPE 词表与合并表 | 离线文本生成与教师蒸馏 |
| `easyllm-data.zip` | [11 个文件](data.sha256)：`data/` 下的训练、验证、开发、留出数组及基线逐词损失 | 完整指标复测与重新训练 |

> 提示：如果只想体验模型续写故事，仅下载 `easyllm-models.zip` 即可，无需下载体积较大的 `easyllm-data.zip`。

概率集成配置文件 [weights/blend64.json](../weights/blend64.json) 随源码保存在仓库中。数据来源与去重细节见 [DATA_SOURCES.md](../DATA_SOURCES.md)。原生融合算子（`--native`）依赖 Windows CUDA + NVRTC（Ampere 及以上架构）；其余平台可直接使用默认便携模式。

## 校验解压结果

~~~bash
python easyllm.py verify --assets models
python easyllm.py verify --assets data
~~~

核对全部附件可直接运行 `python easyllm.py verify`。如提示缺失文件，请检查解压时是否多出了一层嵌套目录。请仅加载来自可信 Release 的权重文件。

## 从公开数据重建训练集（可选）

如果需要自行从 `Easy-LLM data-v1` 发布版重建清理后的 BPE 训练集，请准备好原始样本文件（`data/TinyStories-sample/`）及模型附件中的 `tokenizer/vocab.json`，然后显式启用 `--download`：

~~~bash
python src/rebuild.py . --download --out runs/rebuilt
~~~
