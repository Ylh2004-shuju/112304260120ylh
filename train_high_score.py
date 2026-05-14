# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 高分优化版
=====================================
专门针对提升 mAP@0.5 分数进行优化

优化策略：
1. 使用YOLOv8s（比m更快，精度相近）
2. 增强数据增强策略
3. 优化超参数配置
4. 更长的训练周期
5. 测试时增强(TTA)

作者：杨淋皓
学号：112304260120
目标：mAP@0.5 > 0.90
"""

import os
import sys
from pathlib import Path

# ============================================================
# 环境设置（解决字体和显示问题）
# ============================================================
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')

from ultralytics import YOLO

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
DATA_YAML = DATA_DIR / "data_fixed.yaml"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
BEST_MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "traffic_sign_optimized" / "weights" / "best.pt"


def train_optimized():
    """
    高分优化版训练 - 目标 mAP@0.5 > 0.90
    
    关键优化点：
    1. 模型选择: YOLOv8s (Small) - 平衡速度和精度
    2. 图像尺寸: 640 (标准)
    3. Epochs: 150 (足够长)
    4. Batch: 16 (根据显存调整)
    5. 强数据增强
    6. 优化学习率调度
    """
    
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测 - 高分优化版")
    print("="*70)
    print("  目标: mAP@0.5 > 0.90")
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)
    
    # 选择模型版本
    # 可选: 'yolov8n.pt' (nano, 快), 'yolov8s.pt' (small, 推荐), 
    #       'yolov8m.pt' (medium), 'yolov8l.pt' (large)
    MODEL_NAME = 'yolov8s.pt'  # ⭐ 推荐：平衡精度和速度
    
    print(f"\n📦 模型配置:")
    print(f"   版本: {MODEL_NAME}")
    print(f"   特点: Small版本，适合中等数据集")
    
    # 加载预训练模型
    model = YOLO(MODEL_NAME)
    
    print(f"\n⚙️  训练参数（已优化）:")
    print(f"   Epochs: 150 (原100)")
    print(f"   Image Size: 640x640")
    print(f"   Batch Size: 16")
    print(f"   Patience: 30 (原20)")
    print(f"\n🎨 数据增强（增强版）:")
    print(f"   Mosaic: 1.0")
    print(f"   MixUp: 0.15 (原0，开启可提升泛化)")
    print(f"   CopyPaste: 0.1 (原0)")
    print(f"   旋转: ±15° (原±10°)")
    print(f"   平移: ±15% (原±10%)")
    print(f"   缩放: 0.6 (原0.5)")
    print(f"   HSV增强: H:0.015 S:0.7 V:0.5")
    
    # 开始优化训练
    print(f"\n🚀 开始优化训练...")
    print(f"   预计时间: 30-60分钟\n")
    
    results = model.train(
        # ===== 数据配置 =====
        data=str(DATA_YAML),
        
        # ===== 训练轮次 =====
        epochs=150,              # ⭐ 增加：100→150
        patience=30,             # ⭐ 增加：20→30（更耐心）
        
        # ===== 图像配置 =====
        imgsz=640,               # 标准尺寸
        
        # ===== 批次配置 =====
        batch=16,                # 根据GPU显存调整（8/16/32）
        
        # ===== 设备配置 =====
        device=0,                 # GPU，如果显存不足改 'cpu'
        workers=4,
        
        # ===== 优化器和学习率 =====
        optimizer='AdamW',       # ⭐ 改用AdamW（通常更好）
        lr0=0.005,               # ⭐ 降低初始学习率：0.01→0.005
        lrf=0.01,                # 最终学习率因子
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,         # ⭐ 增加：3→5
        warmup_momentum=0.8,
        warmup_bias_lr=0.05,
        cos_lr=True,             # 余弦学习率调度
        
        # ===== 数据增强（关键优化！）=====
        mosaic=1.0,
        mixup=0.15,              # ⭐ 开启MixUp（原0）
        copy_paste=0.1,          # ⭐ 开启CopyPaste（原0）
        degrees=15.0,            # ⭐ 增加：10→15
        translate=0.15,          # ⭐ 增加：0.1→0.15
        scale=0.6,               # ⭐ 增加：0.5→0.6
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.5,               # ⭐ 增加：0.4→0.5
        
        # ===== 高级功能 =====
        amp=True,                # 混合精度训练
        cache=True,              # 缓存加速
        save=True,
        save_period=10,
        val=True,
        plots=False,             # 禁用自动绑图（避免字体问题）
        exist_ok=True,
        overwrite=True,
        
        # ===== 实验名称 =====
        name='traffic_sign_optimized',  # ⭐ 新名称，不覆盖旧结果
        project='runs/detect',
        
        # ===== 其他优化 =====
        close_mosaic=15,         # 最后15个epoch关闭mosaic
        pretrained=True,
        verbose=True,
        seed=42,
        deterministic=True,
        
        # ===== Loss权重（微调）=====
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    best_model = 'runs/detect/traffic_sign_optimized/weights/best.pt'
    
    print(f"\n{'='*70}")
    print(f"  ✅ 优化训练完成！")
    print(f"{'='*70}")
    print(f"\n📁 最佳模型位置: {best_model}")
    
    if Path(best_model).exists():
        size_mb = Path(best_model).stat().st_size / (1024*1024)
        print(f"   文件大小: {size_mb:.1f} MB")
    
    return best_model


def validate_and_show_results(model_path):
    """验证模型并显示结果指标"""
    print(f"\n{'='*70}")
    print(f"  📊 验证模型性能")
    print(f"{'='*70}")
    
    model = YOLO(model_path)
    
    # 在验证集上评估
    results = model.val(
        data=str(DATA_YAML),
        split='val',
        conf=0.001,
        iou=0.5,            # ⭐ 使用IoU=0.5计算mAP（比赛指标）
        max_det=300,
        verbose=True
    )
    
    print(f"\n📈 性能指标（关键！）:")
    print(f"   mAP@0.5:     {results.box.map50:.4f} ⭐ 核心指标")
    print(f"   mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"   Precision:  {results.box.mp:.4f}")
    print(f"   Recall:     {results.box.mr:.4f}")
    
    if results.box.map50 > 0.90:
        print(f"\n   🎉 太棒了！mAP@0.5 超过0.90！预期Kaggle分数会很高！")
    elif results.box.map50 > 0.85:
        print(f"\n   👍 不错！mAP@0.5 达到{results.box.map50:.4f}，属于良好水平")
    else:
        print(f"\n   💪 继续努力！可以尝试调整参数重新训练")
    
    return results


def predict_with_tta(model_path):
    """
    使用测试时增强(TTA)生成高质量预测
    
    TTA可以通过多次预测并平均来提高精度
    """
    print(f"\n{'='*70}")
    print(f"  🔍 高质量推理（TTA增强）")
    print(f"{'='*70}")
    
    model = YOLO(model_path)
    
    test_dir = Path(TEST_DIR)
    image_paths = sorted([p for p in test_dir.iterdir() 
                         if p.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    print(f"\n📸 测试图片: {len(image_paths)} 张")
    print(f"⚙️  推理配置:")
    print(f"   测试时增强(TTA): 启用")
    print(f"   图像尺寸: 640")
    print(f"   置信度阈值: 0.001 (保留所有预测)\n")
    
    # 使用TTA进行推理
    predictions = []
    
    for idx, img_path in enumerate(image_paths, 1):
        try:
            # TTA推理：augment=True会自动应用测试时增强
            result = model.predict(
                str(img_path),
                conf=0.001,
                save=False,
                verbose=False,
                device='cpu',           # 使用CPU避免显存问题
                imgsz=640,
                augment=True,           # ⭐ 启用TTA
                half=False,
            )[0]
            
            image_id = img_path.name
            
            if result.boxes is not None:
                for box in result.boxes:
                    xc, yc, w, h = box.xywhn[0].tolist()
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    
                    predictions.append({
                        'image_id': image_id,
                        'class_id': class_id,
                        'x_center': round(xc, 6),
                        'y_center': round(yc, 6),
                        'width': round(w, 6),
                        'height': round(h, 6),
                        'confidence': round(confidence, 6)
                    })
            
            # 进度显示
            if idx % 100 == 0 or idx == len(image_paths):
                pct = idx * 100 // len(image_paths)
                print(f"   进度: [{idx}/{len(image_paths)}] ({pct}%) - 已生成 {len(predictions)} 条")
                
        except Exception as e:
            print(f"   ⚠️ 处理失败 [{img_path.name}]: {e}")
            continue
    
    # 保存CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / 'submission_yolov8_optimized.csv'
    
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        import csv as csv_module
        writer = csv_module.DictWriter(
            f,
            fieldnames=['image_id', 'class_id', 'x_center', 'y_center',
                       'width', 'height', 'confidence']
        )
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"\n{'='*70}")
    print(f"  ✅ 推理完成！")
    print(f"{'='*70}")
    print(f"\n📊 统计:")
    print(f"   总预测数: {len(predictions)}")
    print(f"   图片数量: {len(image_paths)}")
    print(f"   平均每张: {len(predictions)/max(len(image_paths),1):.1f} 个目标")
    
    file_size = csv_path.stat().st_size / 1024
    print(f"\n📁 输出文件:")
    print(f"   路径: {csv_path}")
    print(f"   大小: {file_size:.1f} KB")
    
    return csv_path


def main():
    """主函数"""
    print("\n" + "="*70)
    print("  🚦 交通标志检测 - 高分优化系统")
    print("="*70)
    print("\n💡 本脚本专为提升 mAP@0.5 分数设计")
    print("   优化点：更强的数据增强、更长的训练、TTA推理\n")
    
    # Step 1: 优化训练
    print("[Step 1/3] 开始优化训练...")
    best_model = train_optimized()
    
    if not Path(best_model).exists():
        print("\n❌ 训练失败！检查错误信息")
        return
    
    # Step 2: 验证性能
    print("\n[Step 2/3] 验证模型...")
    validate_and_show_results(best_model)
    
    # Step 3: TTA推理生成CSV
    print("\n[Step 3/3] 生成高质量提交文件...")
    csv_file = predict_with_tta(best_model)
    
    print(f"\n{'='*70}")
    print(f"  🎉 全部完成！")
    print(f"{'='*70}")
    print(f"\n📝 提交指南:")
    print(f"   1. 文件位置: {csv_file}")
    print(f"   2. 访问Kaggle比赛页面")
    print(f"   3. 上传 submission_yolov8_optimized.csv")
    print(f"   4. 查看评分（预期 mAP@0.5 > 0.90）\n")


if __name__ == '__main__':
    main()
