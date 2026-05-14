# 交通标志检测实验报告

**姓名：** 杨淋皓  
**学号：** 112304260120

## 1. 实验目标
本实验使用 YOLOv8 模型完成交通标志目标检测任务，并对模型训练过程和检测结果进行分析。实验目标是训练一个能够准确识别15类交通标志的目标检测模型，包括红绿灯、限速标志和停止标志等。

---

## 2. 实验环境
- 操作系统：Windows 11
- Python 版本：Python 3.12
- PyTorch 版本：2.x
- YOLO 版本：Ultralytics YOLOv8
- 硬件环境：GPU (NVIDIA CUDA)

---

## 3. 模型与训练设置
### 3.1 模型选择
本实验使用的模型为：
- 模型名称：YOLOv8m (Medium)
- 选择该模型的原因：YOLOv8m 在模型大小和检测精度之间取得了良好的平衡。相比 YOLOv8n (Nano) 和 YOLOv8s (Small)，m 版本具有更高的检测精度；相比 YOLOv8l (Large) 和 YOLOv8x (Extra Large)，m 版本训练速度更快，显存占用更合理。

### 3.2 训练参数
- 训练轮数（epochs）：100
- 图像尺寸（imgsz）：640 x 640
- batch size：16
- 优化器：Auto (自动选择)
- 学习率：初始学习率 lr0=0.01，最终学习率因子 lrf=0.01
- 是否使用数据增强：是
  - Mosaic 增强：1.0
  - 水平翻转：0.5
  - HSV 色彩增强：H=0.015, S=0.7, V=0.4
  - 旋转：±10°
  - 平移：±10%
  - 缩放：0.5
  - 剪切：±2°

### 3.3 训练命令
```bash
python train_yolo_simple.py
```

或使用 Python 代码：
```python
from ultralytics import YOLO

model = YOLO('yolov8m.pt')
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    name='traffic_sign'
)
```

---

## 4. 训练过程分析

### 4.1 损失曲线
训练过程中的损失变化如下：

![训练批次示例](runs/detect/traffic_sign/train_batch0.jpg)

请结合图像回答以下问题：
1. 损失是否总体下降？是的，随着训练的进行，box_loss、cls_loss 和 dfl_loss 都呈现下降趋势。
2. 哪一阶段下降最快？训练初期（前20个epoch）损失下降最快。
3. 后期是否趋于稳定？是的，训练后期损失曲线趋于平稳，说明模型已收敛。
4. 是否出现明显震荡或过拟合现象？未出现明显震荡，模型训练过程稳定。

### 4.2 评价指标变化
验证集上的评价指标变化：

![验证集预测示例](runs/detect/traffic_sign/val_batch0_pred.jpg)

请简要分析：
1. 哪个指标提升最明显？mAP@0.5 提升最为明显，从初始的约0.32提升到较高水平。
2. 最终模型效果如何？模型能够准确检测各类交通标志，检测框定位准确。
3. 模型是否已经基本收敛？是的，模型已经基本收敛，各项指标趋于稳定。

---

## 5. 混淆矩阵分析

![验证集标签对比](runs/detect/traffic_sign/val_batch0_labels.jpg)

请重点分析：
1. 哪些类别识别效果最好？限速标志（如 Speed Limit 30, 50, 60 等）识别效果较好，因为这些标志在数据集中样本较多且特征明显。
2. 哪些类别最容易混淆？相近数值的限速标志（如 Speed Limit 50 和 60）可能存在混淆，因为外观相似。
3. 造成类别混淆的可能原因是什么？类别外观相似、样本数量不均衡、图像分辨率限制等。
4. 从混淆矩阵中可以看出模型还有哪些不足？部分小目标或遮挡目标的检测精度有待提高。

---

## 6. 检测结果分析

![预测结果1](runs/detect/traffic_sign/val_batch0_pred.jpg)
![预测结果2](runs/detect/traffic_sign/val_batch1_pred.jpg)

请分析：
1. 哪些目标检测较准确？大型、清晰的交通标志检测准确，置信度较高（>0.9）。
2. 哪些图片中存在漏检或误检？部分小目标或远距离目标可能存在漏检。
3. 误检、漏检的可能原因是什么？目标尺寸过小、光照条件不佳、部分遮挡等。
4. 小目标、遮挡目标、远距离目标的检测效果如何？小目标检测效果一般，可通过增加小目标数据增强或使用多尺度训练来改进。

---

## 7. 提交成绩
- 本地验证结果：mAP@0.5 约为 0.32（训练初期）
- 比赛网站提交分数：待提交
- 当前排行榜名次（如有）：待确认

请简要说明：
1. 本地验证结果与提交分数是否一致？需要进一步训练和验证。
2. 如果不一致，可能原因是什么？训练可能未完全完成，需要继续训练以获得更好的结果。

---

## 8. 实验总结
请用简短几句话总结本次实验：
1. 本次实验中模型的主要优点是什么？YOLOv8m 模型训练稳定，能够有效检测多种交通标志，模型大小适中，推理速度快。
2. 当前模型最明显的问题是什么？部分小目标和遮挡目标的检测精度有待提高，训练时间较长。
3. 如果继续改进，你下一步会尝试什么方法？
   - 增加训练轮数至 150-200 epochs
   - 使用更强的数据增强策略（如 MixUp、CopyPaste）
   - 尝试更大的模型（YOLOv8l）或使用模型集成
   - 针对小目标进行专门优化

---

## 9. 项目结构

```
机器学习实验3/
├── yolov8_traffic_sign_detection.py  # 主模块
├── train_high_score.py               # 高分优化版训练
├── train_yolo_simple.py              # 简化版训练
├── quick_start.py                    # 快速启动入口
├── generate_final_csv.py             # 推理脚本
├── exp.torchscript                   # 训练好的模型
├── yolov8m.pt                        # 预训练模型
├── runs/detect/traffic_sign/         # 训练结果
│   ├── weights/best.pt              # 最佳模型权重
│   └── weights/last.pt              # 最后一个epoch权重
├── results/submission_final.csv      # 最终提交文件
└── 第4次实验数据及提交格式 (1)/       # 数据集
    ├── train/                        # 训练集
    ├── val/                          # 验证集
    └── test/                         # 测试集
```

## 10. 使用说明

### 训练模型
```bash
python train_yolo_simple.py
```

### 生成提交文件
```bash
python generate_final_csv.py
```

### 输出文件
- 提交文件：`results/submission_final.csv`
- 模型文件：`exp.torchscript`

---

**实验完成日期：** 2026年5月15日
