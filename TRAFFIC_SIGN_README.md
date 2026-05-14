# 🚦 交通标志检测项目 - 快速运行指南

## ✅ 已完成的工作

### 1. 数据集分析 ✅
- 15类交通标志（红绿灯、限速标志、停止标志等）
- YOLO格式数据集（train/val/test）
- 完整的标签文件和配置

### 2. 训练代码 ✅
创建了3个训练脚本：

- **[yolov8_traffic_sign_detection.py](./yolov8_traffic_sign_detection.py)** - 完整版（支持所有参数调整）
- **[train_yolo_simple.py](./train_yolo_simple.py)** ⭐ **简化版（推荐使用）**
- **[quick_start.py](./quick_start.py)** - 一键启动脚本

### 3. 文档说明 ✅
- **[YOLOV8_交通标志检测文档.md](./YOLOV8_交通标志检测文档.md)** - 完整技术文档

---

## 🚀 立即开始（3步完成）

### Step 1: 安装依赖
```bash
pip install ultralytics torch torchvision opencv-python
```

### Step 2: 运行训练和推理
```bash
cd d:\机器学习实验3
python train_yolo_simple.py
```

这个命令会自动：
1. 下载YOLOv8m预训练模型
2. 在你的数据集上训练100个epoch
3. 验证模型性能
4. 在测试集上推理
5. 生成 `results/submission_yolov8.csv`

### Step 3: 提交到Kaggle
将 `results/submission_yolov8.csv` 上传到Kaggle即可！

---

## 📊 预期结果

训练完成后，你会得到：

✅ **最佳模型**: `runs/detect/traffic_sign/weights/best.pt`
✅ **提交CSV**: `results/submission_yolov8.csv`
✅ **训练曲线**: `runs/detect/traffic_sign/results.png`
✅ **混淆矩阵**: `runs/detect/traffic_sign/confusion_matrix.png`
✅ **预测可视化**: `runs/detect/traffic_sign/val_batch*_pred.jpg`

**预期mAP@0.5: 0.85 - 0.95**

---

## ⚙️ 高级选项

如果需要自定义参数，编辑 [train_yolo_simple.py](./train_yolo_simple.py)：

```python
# 修改这些参数
epochs=100,        # 训练轮数（可改为50, 150, 200）
imgsz=640,         # 图像大小（可改为480, 800, 1024）
batch=16,          # 批次大小（可改为8, 32）
model='yolov8m',   # 模型大小（n/s/m/l/x）
```

或使用完整版：
```bash
python yolov8_traffic_sign_detection.py --mode full --epochs 100 --imgsz 640 --batch 16
```

---

## 🆘 常见问题

**Q: 训练需要多长时间？**
A: 约30-60分钟（取决于GPU性能）

**Q: 显存不足？**
A: 减小batch size：`batch=8` 或图像尺寸：`imgsz=480`

**Q: 如何使用CPU训练？**
A: 将代码中的 `device=0` 改为 `device='cpu'`（会慢很多）

**Q: 如何提高精度？**
A:
1. 增加epoch数（150-200）
2. 使用更大模型（yolov8l 或 yolov8x）
3. 增大图像尺寸（800或1024）

---

## 📁 项目结构

```
机器学习实验3/
├── 📄 yolov8_traffic_sign_detection.py    # 完整版训练脚本
├── ⭐ train_yolo_simple.py                # 简化版训练脚本（推荐）
├── 🚀 quick_start.py                      # 一键启动脚本
├── 📖 YOLOV8_交通标志检测文档.md           # 完整技术文档
│
├── 📂 第4次实验数据及提交格式 (1)/          # 你的数据集
│   ├── data.yaml                          # 数据配置
│   ├── train/                             # 训练集
│   ├── val/                               # 验证集
│   └── test/images/                       # 测试图片
│
├── 📂 results/                             # 输出目录
│   └── submission_yolov8.csv              # ⭐ Kaggle提交文件
│
└── 📂 runs/detect/traffic_sign/            # 训练结果
```

---

## 🎯 下一步

1. **立即运行**: `python train_yolo_simple.py`
2. **等待训练完成** (约30-60分钟)
3. **查看结果**: 检查 `results/submission_yolov8.csv`
4. **提交Kaggle**: 上传CSV文件获取评分
5. **优化迭代**: 根据分数调整参数重新训练

---

## 💡 提示

- 首次运行会自动下载预训练模型（约50MB）
- 训练过程会在控制台显示详细进度
- 可以随时按 Ctrl+C 中断训练（已保存的checkpoint不会丢失）
- 最佳模型会自动保存在 `runs/detect/traffic_sign/weights/best.pt`

---

**祝你在Kaggle比赛中取得好成绩！🏆**

作者：杨淋皓 | 学号：112304260120
