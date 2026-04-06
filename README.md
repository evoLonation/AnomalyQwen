# AnomalyQwen

AnomalyQwen 基于 Qwen3-VL 官方仓库进行二次开发，面向工业质检、医疗影像等异常理解场景，围绕异常检测、异常推理与异常定位三个核心任务，对 `Qwen/Qwen3-VL-4B-Instruct` 进行了视觉专家融合、监督微调（SFT）和 GRPO 强化学习训练。

## 1. 项目简介

### 1.1 项目背景

现有 Qwen3-VL 具备优秀的通用图像理解和多模态推理能力，但在工业缺陷、医疗异常等专业场景中，仍存在以下不足：

- 对细粒度异常区域的感知能力有限；
- 对异常成因、类型与上下文关系的推理不够稳定；
- 对异常位置的结构化输出能力不足。

因此，本项目基于 Qwen3-VL 4B 模型，结合异常视觉专家、两阶段 SFT 和 GRPO 强化学习，构建一个具备以下能力的多模态大模型：

- 异常检测：判断图像中是否存在异常；
- 异常推理：结合图像内容回答异常相关问题；
- 异常定位：输出异常区域的坐标框。

### 1.2 项目目标

本项目希望形成一条较完整的异常多模态训练链路：

1. 训练异常视觉专家，提取异常相关语义。
2. 将视觉专家接入 Qwen3-VL 主干，构造带异常 token 的模型。
3. 基于构造好的异常推理问答数据进行两阶段 SFT。
4. 基于框级奖励设计开展 GRPO 强化学习，增强定位能力。
5. 在检测、推理、定位三个维度完成统一评估。

### 1.3 仓库结构

```text
.
├── qwen3_vl_custom/        # 异常专家接入、SFT 训练、模型改造
├── grpo/                   # GRPO 训练
├── data/                   # 检测数据集、BBoxDataset 等
├── eval/                   # 检测 / 推理 / 定位评估
└── requirements.txt        # 项目依赖
```

## 2. 环境安装

### 2.1 建议环境

- Python 3.10
- CUDA 环境可用
- 建议使用 `torch==2.6.0`
- 建议使用支持 `flash_attention_2` 的 GPU 环境

### 2.2 安装依赖

```bash
conda create -n anomalyqwen python=3.10 -y
conda activate anomalyqwen

pip install --upgrade pip
pip install -r requirements.txt
```

## 3. 视觉专家

### 3.1 方法概述

本项目引入异常视觉专家模块，用于增强模型对异常区域的表征能力。

其核心思想是：

- 基于 Q-Former 机制构造可学习的 `query tokens`；
- 从视觉专家 patch tokens 中抽取异常语义特征；
- 将提取到的异常语义映射为可注入 Qwen3-VL 的异常 token 表征；
- 在主模型推理时与原始视觉表示共同参与生成。

当前实现位于：

- `qwen3_vl_custom/anomaly_expert.py`
- `qwen3_vl_custom/modeling_qwen3_vl.py`
- `qwen3_vl_custom/processing_qwen3_vl.py`
- `qwen3_vl_custom/build.py`

### 3.2 视觉专家预训练

视觉专家的专门预训练不在本仓库中完成，而是在 `AnomalyEvaluator` 项目的 `qwen3_vl` 目录中完成。该阶段会训练 Q-Former 风格的异常专家参数，并生成后续接入主模型所需 checkpoint。

1. 在 `AnomalyEvaluator` 项目中完成视觉专家预训练。
2. 获得对应任务目录，例如：
   - `.../AnomalyEvaluator/results/qwen3_vl_expert/<task_name>`
3. 该目录下应包含：
   - `total_state.json`
   - `ckpt/ckpt_epoch_x.pt`

### 3.3 接入原版 Qwen3-VL

完成专家预训练后，可通过 `qwen3_vl_custom/build.py` 将异常专家参数注入到原版 Qwen3-VL 中，得到带异常专家的初始化模型。

示例命令：

```python
from qwen3_vl_custom.build import build_model

build_model(
    base_model_path="Qwen/Qwen3-VL-4B-Instruct",                      
anomaly_task_dir="/root/zhaozy/AnomalyEvaluator/results/qwen3_vl_expert/all",
    anomaly_epoch=-1,
    output_dir="./output/qwen3_vl_anomaly",
    trainable_scope="anomaly_only",
    dtype="bfloat16",
)
```

## 4. 微调（SFT）

### 4.1 训练思路

本项目在异常专家接入后的模型上进行两阶段 SFT，主要参考 `qwen3_vl_custom/` 下的实现与脚本：

- `qwen3_vl_custom/sft.py`
- `qwen3_vl_custom/sft_qwen3_4b_anomalyov_stage1.sh`
- `qwen3_vl_custom/sft_qwen3_4b_anomalyov_stage2.sh`

其中：

- Stage 1 主要训练异常 MLP，并混合复杂异常数据与简单 QA 数据；
- Stage 2 在 Stage 1 基础上继续训练，并结合 LoRA 对模型进行进一步适配。

### 4.2 Stage 1 训练命令

```bash
bash qwen3_vl_custom/sft_qwen3_4b_anomalyov_stage1.sh
bash qwen3_vl_custom/sft_qwen3_4b_anomalyov_stage2.sh
```

### 4.3 单阶段基线 SFT

如果需要跑一个使用原始模型的基线版本，可直接使用：

```bash
bash qwen3_vl_custom/sft_qwen3_4b_anomalyov.sh
```

## 5. GRPO 强化学习

### 5.1 简单 QA 预热数据

仓库中提供了简单 QA 数据构造脚本 `qwen3_vl_custom/build_simple_qa_json.py`，可以用于预热阶段的数据准备。

```python
from qwen3_vl_custom.build_simple_qa_json import main
main(
    dataset="mvtecad",
    output="/root/zhaozy/AnomalyOV_data/jsons/simple_mvtecad_qa.json",
    per_category_limit=0,
    seed=42,
    data_root="/root/zhaozy",
)

main(
    dataset="realiad",
    output="/root/zhaozy/AnomalyOV_data/jsons/simple_realiad_qa.json",
    per_category_limit=200,
    seed=42,
    data_root="/root/zhaozy",
)
```

### 5.2 GRPO 训练命令

```bash
python -m train.grpo main \
  --base-model-path Qwen/Qwen3-VL-4B-Instruct \
  --sft-adapter-path ./output/qwen3vl-4b-anomalyov-stage2 \
  --datasets mvtecad,visa,realiad \
  --output-dir ./output/grpo_single_box \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --num-generations 4 \
  --num-train-epochs 3 \
  --learning-rate 4e-6 \
  --bf16 True
```

## 6. 项目评估

### 6.1 异常检测

任务目标：判断图像是否存在异常。

评估指标：

- Accuracy
- Precision
- Recall
- F1
- TP / TN / FP / FN

示例命令：

```bash
python -m eval.detection main \
  --name detection_visa \
  --model-path ./output/qwen3vl-4b-anomalyov-stage2 \
  --dataset visa \
  --bf16 True \
  --anomaly True
```

### 6.2 异常推理

任务目标：基于异常图像完成多轮问答推理。

默认评估脚本读取：

- `bench_json`：QA 标注文件，例如 `visa_dr.json`
- `image_root`：图像根目录

评估指标：

- BERTScore F1

示例命令：

```bash
python -m eval.reasoning main \
  --name reasoning_visa_dr \
  --model-path ./output/qwen3vl-4b-anomalyov-stage2 \
  --bench-json /root/zhaozy/AnomalyOV_data/jsons/visa_dr.json \
  --image-root /root/zhaozy/AnomalyOV_data/images \
  --bf16 True \
  --anomaly True
```

### 6.3 异常定位

任务目标：输出异常区域的边界框。

评估指标：

- Parsed Rate
- Anomaly Hit Rate @ IoU=0.5
- Anomaly Mean Best IoU
- Box Precision @ IoU=0.5
- Box Recall @ IoU=0.5
- Box F1 @ IoU=0.5
- Normal Empty Prediction Rate

示例命令：

```bash
python -m eval.localization main \
  --model-name anomaly_stage2 \
  --model-path ./output/qwen3vl-4b-anomalyov-stage2 \
  --dataset visa \
  --bf16 True \
  --anomaly True \
  --visualize True
```

启用 `--visualize True` 后，会在结果目录下额外输出定位结果可视化图片。

## 7. 推理与部署

### 7.1 专用异常 Demo

该 Demo 支持两个任务页签：

- `异常推理`：单图问答，支持 `baseline` 与 `ours` 切换；
- `异常定位`：输出 JSON 框并叠加可视化，支持 `baseline` 与 `ours` 切换。

推荐命令：

```bash
uv run python web_demo_anomaly.py \
  --baseline-model-path Qwen/Qwen3-VL-4B-Instruct \
  --reasoning-ours-model-path output/qwen3vl-4b-anomalyov-stage2 \
  --reasoning-ours-base-model-path output/qwen3vl-4b-anomalyov-stage1 \
  --localization-ours-model-path output/grpo_single_box2 \
  --localization-ours-base-model-path Qwen/Qwen3-VL-4B-Instruct \
  --showcase-manifest assets/showcase/manifest.json \
  --server-port 7860 \
  --server-name 127.0.0.1
```

## 8. 效果展示

### 8.1 异常推理案例

![Anomaly Reasoning Case](assets/showcase/reasoning_case.png)

### 8.2 Demo 界面预览

![Demo Preview](assets/showcase/demo_preview.png)

### 8.3 异常定位案例

![Anomaly Localization Case](assets/showcase/localization_case.png)
