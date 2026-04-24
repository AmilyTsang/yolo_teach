# YOLOv5 目标检测学习指南

## 一、项目概述

YOLOv5 是一个高效、实时的目标检测算法，由 Ultralytics 公司开发。该项目基于 PyTorch 框架实现，具有速度快、精度高、易于部署等特点。

### 1.1 项目结构

```
yolov5-master/
├── models/                 # 模型定义
│   ├── yolov5n.yaml       # nano 版本（最小）
│   ├── yolov5s.yaml       # small 版本
│   ├── yolov5m.yaml       # medium 版本
│   ├── yolov5l.yaml       # large 版本
│   ├── yolov5x.yaml       # xlarge 版本（最大）
│   ├── yolo.py            # YOLO 模型实现
│   ├── common.py          # 通用模块
│   └── experimental.py    # 实验性模块
├── data/                   # 数据集配置
├── utils/                  # 工具函数
│   ├── dataloaders.py     # 数据加载器
│   ├── general.py         # 通用工具
│   ├── torch_utils.py     # PyTorch 工具
│   ├── loss.py            # 损失函数
│   ├── metrics.py         # 评估指标
│   └── plots.py           # 可视化
├── runs/                   # 训练/推理结果
├── train.py                # 训练脚本
├── val.py                  # 验证脚本
├── detect.py               # 推理脚本
└── 转换的脚本.py            # 结果转换脚本
```

### 1.2 模型版本对比

| 模型 | 参数量 | 计算量 | 速度 | 精度 |
|------|--------|--------|------|------|
| YOLOv5n | 1.9M | 4.5G | 最快 | 较低 |
| YOLOv5s | 7.2M | 16.5G | 快 | 中等 |
| YOLOv5m | 21.2M | 49.0G | 中等 | 较高 |
| YOLOv5l | 46.5M | 109.1G | 较慢 | 高 |
| YOLOv5x | 86.7M | 205.7G | 最慢 | 最高 |

## 二、核心原理

### 2.1 YOLO 算法思想

YOLO（You Only Look Once）的核心思想是将目标检测问题转化为回归问题：

1. **单次前向传播**：只需一次网络前向传播即可完成检测
2. **网格划分**：将图像划分为 S×S 的网格
3. **边界框预测**：每个网格预测多个边界框和置信度
4. **类别预测**：同时预测目标的类别概率

### 2.2 网络架构

YOLOv5 的网络架构分为三个部分：

#### 2.2.1 Backbone（主干网络）

负责提取图像特征，主要包含：

- **Focus 结构**：将图像宽高信息压缩到通道维度
- **C3 模块**：跨阶段局部网络，提取丰富特征
- **SPPF 模块**：空间金字塔池化，增加感受野

**示例配置（yolov5s.yaml）**：
```yaml
backbone:
  [
    [-1, 1, Conv, [64, 6, 2, 2]],      # 0-P1/2
    [-1, 1, Conv, [128, 3, 2]],        # 1-P2/4
    [-1, 3, C3, [128]],
    [-1, 1, Conv, [256, 3, 2]],        # 3-P3/8
    [-1, 6, C3, [256]],
    [-1, 1, Conv, [512, 3, 2]],        # 5-P4/16
    [-1, 9, C3, [512]],
    [-1, 1, Conv, [1024, 3, 2]],       # 7-P5/32
    [-1, 3, C3, [1024]],
    [-1, 1, SPPF, [1024, 5]],          # 9
  ]
```

#### 2.2.2 Neck（颈部网络）

负责特征融合，使用 PANet（Path Aggregation Network）结构：

- **上采样**：将深层特征上采样到浅层
- **特征拼接**：融合不同尺度的特征
- **C3 模块**：进一步提取特征

#### 2.2.3 Head（检测头）

负责输出检测结果：

- **多尺度检测**：P3/8、P4/16、P5/32 三个尺度
- **锚框机制**：每个尺度使用 3 个预定义的锚框
- **输出格式**：[x, y, w, h, obj_conf, class_probs]

### 2.3 关键技术

#### 2.3.1 Mosaic 数据增强

将 4 张图片随机拼接成 1 张图片，增加小目标检测能力。

**优点**：
- 丰富检测目标的背景
- 提升小目标检测性能
- 减少 batch size 需求

#### 2.3.2 自适应锚框计算

根据训练数据集自动计算最优锚框尺寸。

```python
# 使用 K-means 聚类计算锚框
python train.py --data data.yaml --img 640 --batch 16 --epochs 100
```

#### 2.3.3 损失函数

YOLOv5 使用三种损失：

1. **边界框损失（Box Loss）**：CIoU Loss
2. **目标置信度损失（Objectness Loss）**：BCE Loss
3. **分类损失（Classification Loss）**：BCE Loss

**总损失**：
```
Loss = λ1 * Box_Loss + λ2 * Obj_Loss + λ3 * Cls_Loss
```

#### 2.3.4 NMS（非极大值抑制）

去除重复检测框，保留最优检测结果。

**步骤**：
1. 按置信度排序
2. 选择置信度最高的框
3. 移除与该框 IoU 超过阈值的框
4. 重复步骤 2-3

## 三、实战应用

### 3.1 环境配置

```bash
# 克隆项目
git clone https://github.com/ultralytics/yolov5
cd yolov5

# 安装依赖
pip install -r requirements.txt

# 验证安装
python detect.py --source data/images/bus.jpg
```

### 3.2 数据集准备

#### 3.2.1 数据集格式

YOLO 格式的数据集结构：

```
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

#### 3.2.2 标签格式

每个图像对应一个 `.txt` 文件，每行表示一个目标：

```
<class_id> <x_center> <y_center> <width> <height>
```

**说明**：
- `class_id`：类别索引（从 0 开始）
- `x_center, y_center`：边界框中心点（归一化到 0-1）
- `width, height`：边界框宽高（归一化到 0-1）

#### 3.2.3 数据集配置文件（data.yaml）

```yaml
# 数据集路径
path: ./datasets/masks  # 数据集根目录
train: images/train     # 训练集
val: images/val         # 验证集

# 类别信息
nc: 1                   # 类别数量
names: ['mask']         # 类别名称
```

### 3.3 模型训练

#### 3.3.1 基本训练

```bash
# 使用预训练权重训练
python train.py --data data.yaml --weights yolov5s.pt --batch-size 16 --epochs 100

# 从头开始训练
python train.py --data data.yaml --weights '' --batch-size 16 --epochs 100
```

#### 3.3.2 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --data | 数据集配置文件 | - |
| --weights | 预训练权重 | yolov5s.pt |
| --img | 输入图像尺寸 | 640 |
| --batch-size | 批次大小 | 16 |
| --epochs | 训练轮数 | 100 |
| --device | 训练设备 | 0 |
| --workers | 数据加载线程数 | 8 |
| --optimizer | 优化器 | SGD |
| --lr0 | 初始学习率 | 0.01 |
| --hyp | 超参数文件 | data/hyps/hyp.scratch.yaml |

#### 3.3.3 训练结果

训练完成后，结果保存在 `runs/train/exp/` 目录：

- `weights/best.pt`：最佳模型权重
- `weights/last.pt`：最后一轮权重
- `results.png`：训练曲线
- `confusion_matrix.png`：混淆矩阵
- `labels_correlogram.jpg`：标签分布

### 3.4 模型验证

```bash
# 验证模型
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --batch-size 16

# 保存预测结果
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --save-txt --save-conf
```

**评估指标**：
- **Precision（精确率）**：预测为正的样本中实际为正的比例
- **Recall（召回率）**：实际为正的样本中被正确预测的比例
- **mAP@0.5**：IoU 阈值为 0.5 时的平均精度
- **mAP@0.5:0.95**：IoU 阈值从 0.5 到 0.95 的平均精度

### 3.5 模型推理

#### 3.5.1 单张图片推理

```bash
python detect.py --weights yolov5s.pt --source data/images/bus.jpg
```

#### 3.5.2 批量推理

```bash
# 推理目录中的所有图片
python detect.py --weights yolov5s.pt --source data/images/

# 推理视频
python detect.py --weights yolov5s.pt --source data/videos/video.mp4

# 使用摄像头
python detect.py --weights yolov5s.pt --source 0
```

#### 3.5.3 推理参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --weights | 模型权重 | yolov5s.pt |
| --source | 输入源 | data/images |
| --imgsz | 输入尺寸 | 640 |
| --conf-thres | 置信度阈值 | 0.25 |
| --iou-thres | NMS IoU 阈值 | 0.45 |
| --save-txt | 保存结果到 txt | False |
| --save-conf | 保存置信度 | False |
| --save-crop | 保存裁剪的目标 | False |
| --show-labels | 显示标签 | True |
| --show-conf | 显示置信度 | True |
| --device | 推理设备 | 0 |
| --view-img | 显示结果 | False |
| --output | 输出目录 | runs/detect |

### 3.6 结果转换

项目中提供了转换脚本，将预测结果转换为 CSV 格式：

```python
# 转换的脚本.py
import os
import pandas as pd

results_path = 'runs/predict-cls-test/exp7/labels'
csv_file = 'test-adam-300.csv'

results = []
for filename in os.listdir(results_path):
    if filename.endswith('.txt'):
        image_name = filename.replace('.txt', '.jpg')
        with open(os.path.join(results_path, filename), 'r') as file:
            first_line = file.readline().strip()
            if first_line:
                parts = first_line.split()
                class_id = int(parts[1])
                results.append({
                    'ImageId': image_name,
                    'ClassId': class_id
                })

df = pd.DataFrame(results)
df.to_csv(csv_file, index=False)
```

## 四、口罩检测项目实战

### 4.1 项目背景

基于 YOLOv5 实现的口罩佩戴检测系统，用于识别人员是否正确佩戴口罩。

### 4.2 数据集

**MaskDataSet 结构**：
```
MaskDataSet/
├── train/
│   ├── images/          # 训练图像
│   └── labels/          # 训练标签
└── valid/
    ├── images/          # 验证图像
    └── labels/          # 验证标签
```

**类别定义**：
- 0: 未佩戴口罩
- 1: 正确佩戴口罩
- 2: 未规范佩戴口罩（可选）

### 4.3 训练配置

```bash
# 训练口罩检测模型
python train.py --data data/mask_data.yaml --weights yolov5s.pt --batch-size 16 --epochs 100 --device 0
```

### 4.4 性能优化

#### 4.4.1 模型选择

- **实时性要求高**：使用 YOLOv5n 或 YOLOv5s
- **精度要求高**：使用 YOLOv5m、YOLOv5l 或 YOLOv5x

#### 4.4.2 数据增强

```yaml
# 数据增强超参数
hsv_h: 0.015        # 色调增强
hsv_s: 0.7          # 饱和度增强
hsv_v: 0.4          # 亮度增强
degrees: 0.0        # 旋转角度
translate: 0.1      # 平移
scale: 0.5          # 缩放
shear: 0.0          # 剪切
perspective: 0.0    # 透视
flipud: 0.0         # 上下翻转概率
fliplr: 0.5         # 左右翻转概率
mosaic: 1.0         # Mosaic 增强概率
mixup: 0.0          # MixUp 增强概率
```

#### 4.4.3 超参数调优

```bash
# 使用遗传算法优化超参数
python train.py --data data.yaml --epochs 100 --evolve
```

### 4.5 模型导出

```bash
# 导出为 ONNX 格式
python export.py --weights yolov5s.pt --include onnx

# 导出为 TorchScript
python export.py --weights yolov5s.pt --include torchscript

# 导出为 TensorRT
python export.py --weights yolov5s.pt --include engine --device 0

# 导出为 OpenVINO
python export.py --weights yolov5s.pt --include openvino
```

## 五、进阶技巧

### 5.1 自定义网络结构

修改 `yolov5s.yaml` 文件来自定义网络结构：

```yaml
# 修改类别数
nc: 1  # 口罩检测只有 1 个类别

# 修改锚框
anchors:
  - [10,13, 16,30, 33,23]  # P3/8
  - [30,61, 62,45, 59,119] # P4/16
  - [116,90, 156,198, 373,326] # P5/32

# 修改网络深度和宽度
depth_multiple: 0.33
width_multiple: 0.50
```

### 5.2 迁移学习

```bash
# 使用 COCO 预训练权重
python train.py --data mask_data.yaml --weights yolov5s.pt --freeze 10

# 微调所有层
python train.py --data mask_data.yaml --weights yolov5s.pt --freeze 0
```

### 5.3 多 GPU 训练

```bash
# 使用所有可用 GPU
python train.py --data data.yaml --batch-size 64 --device 0,1,2,3

# 使用特定 GPU
python train.py --data data.yaml --batch-size 64 --device 0,1
```

### 5.4 断点续训

```bash
# 从最后一轮继续训练
python train.py --resume runs/train/exp/weights/last.pt

# 从指定轮次继续训练
python train.py --resume runs/train/exp/weights/epoch_50.pt
```

## 六、常见问题

### 6.1 过拟合

**解决方案**：
- 增加数据量
- 加强数据增强
- 使用 Dropout
- 早停（Early Stopping）
- 正则化

### 6.2 欠拟合

**解决方案**：
- 增加训练轮数
- 使用更大的模型
- 调整学习率
- 减少正则化

### 6.3 训练不稳定

**解决方案**：
- 减小学习率
- 增加 batch size
- 使用梯度裁剪
- 检查数据质量

### 6.4 小目标检测效果差

**解决方案**：
- 使用更高分辨率输入
- 增加 P2 检测层
- 使用 Mosaic 增强
- 调整锚框尺寸

## 七、性能评估

### 7.1 评估指标

```python
# 计算 mAP
python val.py --weights best.pt --data data.yaml --plots

# 主要指标：
# - Precision: 精确率
# - Recall: 召回率
# - mAP@0.5: IoU=0.5 时的平均精度
# - mAP@0.5:0.95: IoU 从 0.5 到 0.95 的平均精度
```

### 7.2 混淆矩阵

```bash
# 绘制混淆矩阵
python val.py --weights best.pt --data data.yaml --save-txt --save-conf
```

### 7.3 可视化分析

训练完成后，在 `runs/train/exp/` 目录下会生成：

- `results.png`：训练损失和指标曲线
- `confusion_matrix.png`：混淆矩阵
- `labels_correlogram.jpg`：标签相关性图
- `PR_curve.png`：精确率 - 召回率曲线

## 八、部署应用

### 8.1 Flask API 部署

```python
from flask import Flask, request, jsonify
import torch

app = Flask(__name__)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

@app.route('/detect', methods=['POST'])
def detect():
    img = request.files['image']
    results = model(img)
    return jsonify(results.pandas().xyxy[0].to_dict())

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

### 8.2 OpenCV DNN 部署

```python
import cv2
import numpy as np

# 加载模型
net = cv2.dnn.readNetFromONNX('yolov5s.onnx')

# 预处理
blob = cv2.dnn.blobFromImage(img, 1/255.0, (640, 640), swapRB=True, crop=False)

# 推理
net.setInput(blob)
outputs = net.forward()

# 后处理
boxes, confidences, class_ids = post_process(outputs)
```

### 8.3 TensorRT 加速

```bash
# 导出为 TensorRT 引擎
python export.py --weights yolov5s.pt --include engine --device 0

# 使用 TensorRT 推理
python detect.py --weights yolov5s.engine --source image.jpg
```

## 九、学习资源

### 9.1 官方资源

- **GitHub**: https://github.com/ultralytics/yolov5
- **文档**: https://docs.ultralytics.com/
- **Colab**: https://colab.research.google.com/github/ultralytics/yolov5

### 9.2 论文阅读

- **YOLOv5**: https://github.com/ultralytics/yolov5
- **YOLOv4**: https://arxiv.org/abs/2004.10934
- **Original YOLO**: https://arxiv.org/abs/1506.02640

### 9.3 进阶学习

- 深入理解 CNN 原理
- 学习目标检测基础（Faster R-CNN, SSD 等）
- 掌握 PyTorch 框架
- 了解模型压缩和加速技术

## 十、总结

### 10.1 YOLOv5 优势

1. **速度快**：实时检测，满足工业需求
2. **精度高**：在多个基准数据集上表现优异
3. **易部署**：支持多种导出格式
4. **易使用**：简洁的 API 和详细的文档
5. **社区活跃**：持续更新和维护

### 10.2 学习建议

1. **从基础开始**：先理解 CNN 和目标检测基础
2. **动手实践**：通过实际项目加深理解
3. **阅读源码**：深入理解实现细节
4. **调参优化**：学习超参数调优技巧
5. **关注前沿**：跟踪最新研究进展

### 10.3 项目应用方向

- 安防监控
- 自动驾驶
- 工业质检
- 医疗影像
- 零售分析
- 农业监测

---

**学习时间**：建议 2-4 周
**难度等级**：中级
**前置知识**：Python、PyTorch、深度学习基础

**最后更新**：2026-04-24
**维护者**：YOLOv5 学习项目组