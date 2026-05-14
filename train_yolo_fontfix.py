# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 字体问题修复版
======================================
解决Matplotlib字体加载错误

作者：杨淋皓
学号：112304260120
"""

import os
import sys
import csv

# ============================================================
# 关键修复：在导入任何库之前设置Matplotlib
# 解决 RuntimeError: In FT2Font: Can not load face 错误
# ============================================================
os.environ['MPLBACKEND'] = 'Agg'  # 使用非交互式后端
import matplotlib
matplotlib.use('Agg')  # 强制使用Agg后端（不需要GUI）

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

from pathlib import Path
from ultralytics import YOLO

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
DATA_YAML = DATA_DIR / "data_fixed.yaml"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"
MODEL_PATH = PROJECT_ROOT / "yolov8m.pt"


def fix_matplotlib_font():
    """修复Matplotlib字体问题"""
    print("\n🔧 正在修复 Matplotlib 字体配置...")
    
    try:
        # 方法1: 清除字体缓存
        cache_dir = Path.home() / '.matplotlib'
        if cache_dir.exists():
            font_cache = cache_dir / 'fontlist-v330.json'
            if font_cache.exists():
                font_cache.unlink()
                print("   ✅ 已清除字体缓存")
        
        # 方法2: 设置默认字体
        matplotlib.rcParams['font.family'] = 'sans-serif'
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
        matplotlib.rcParams['axes.unicode_minus'] = False
        
        print("   ✅ Matplotlib 配置完成")
        return True
        
    except Exception as e:
        print(f"   ⚠️ 字体配置警告（不影响训练）: {e}")
        return False


def check_paths():
    """检查所有路径"""
    print("\n" + "="*60)
    print("🔍 检查文件和目录...")
    print("="*60)

    checks = [
        ("数据集目录", DATA_DIR),
        ("数据配置", DATA_YAML),
        ("训练集", DATA_DIR / "train" / "images"),
        ("验证集", DATA_DIR / "val" / "images"),
        ("测试集", TEST_DIR),
        ("模型", MODEL_PATH),
    ]

    all_ok = True
    for name, path in checks:
        if path.exists():
            if path.is_dir():
                count = len([p for p in path.iterdir()])
                print(f"✅ {name}: {count} 个项目")
            else:
                size = path.stat().st_size / (1024*1024)
                print(f"✅ {name}: {size:.1f} MB")
        else:
            print(f"❌ {name}: 不存在!")
            all_ok = False

    return all_ok


def train():
    """训练模型"""
    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8 模型")
    print("="*60)

    if not MODEL_PATH.exists():
        print(f"\n❌ 模型不存在: {MODEL_PATH}")
        print("请先下载模型: python download_model.py")
        return None

    model = YOLO(str(MODEL_PATH))
    print(f"✅ 模型加载成功")

    print(f"\n📊 数据配置: {DATA_YAML}")

    # 训练 - 禁用plots避免字体问题，或让YOLO自己处理
    results = model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        device=0,
        workers=4,
        name='traffic_sign',
        exist_ok=True,
        verbose=True,
        seed=42,
        pretrained=True,
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        mosaic=1.0,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        save=True,
        save_period=10,
        cache=True,
        val=True,
        amp=True,
        close_mosaic=10,
        plots=False,  # ⭐ 关键：禁用自动绘图（避免字体错误）
    )

    best_model = 'runs/detect/traffic_sign/weights/best.pt'
    print(f"\n✅ 训练完成！")
    print(f"📁 最佳模型: {best_model}")
    
    # 手动生成结果图（如果需要）
    generate_plots_manually()
    
    return best_model


def generate_plots_manually():
    """手动生成训练曲线图（绕过字体问题）"""
    try:
        results_csv = Path('runs/detect/traffic_sign/results.csv')
        if not results_csv.exists():
            return
        
        import pandas as pd
        
        df = pd.read_csv(results_csv)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss curves
        if 'train/box_loss' in df.columns:
            axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train')
            axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val')
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].legend()
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')

        if 'train/cls_loss' in df.columns:
            axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train')
            axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val')
            axes[0, 1].set_title('Cls Loss')
            axes[0, 1].legend()
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')

        # mAP curves
        if 'metrics/mAP50(B)' in df.columns:
            axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], 'g-', label='mAP@0.5')
            axes[1, 0].set_title('mAP@0.5')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')

        if 'metrics/precision(B)' in df.columns:
            axes[1, 1].plot(df['epoch'], df['metrics/precision(B)'], 'b-', label='Precision')
            if 'metrics/recall(B)' in df.columns:
                axes[1, 1].plot(df['epoch'], df['metrics/recall(B)'], 'r-', label='Recall')
            axes[1, 1].set_title('Precision & Recall')
            axes[1, 1].legend()
            axes[1, 1].set_xlabel('Epoch')

        plt.tight_layout()
        
        plot_path = Path('runs/detect/traffic_sign/training_curves_manual.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 训练曲线已保存: {plot_path}")
        
    except Exception as e:
        print(f"⚠️ 手动绑图失败（不影响模型）: {e}")


def predict(model_path):
    """推理并生成CSV"""
    print("\n" + "="*60)
    print("🔍 开始推理...")
    print("="*60)

    model = YOLO(model_path)
    print("✅ 模型加载成功")

    test_dir = Path(TEST_DIR)
    image_paths = sorted([p for p in test_dir.iterdir() 
                         if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
    
    print(f"📸 找到 {len(image_paths)} 张测试图片")

    predictions = []
    results = model.predict(
        source=[str(p) for p in image_paths],
        conf=0.001,
        save=False,
        verbose=False,
        device=0,
        imgsz=640,
        augment=True
    )

    for result in results:
        image_id = Path(result.path).name
        if result.boxes is None:
            continue
            
        for box in result.boxes:
            x_center, y_center, width, height = box.xywhn[0].tolist()
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            
            predictions.append({
                'image_id': image_id,
                'class_id': class_id,
                'x_center': x_center,
                'y_center': y_center,
                'width': width,
                'height': height,
                'confidence': confidence
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with OUTPUT_CSV.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'class_id', 'x_center', 
                                                 'y_center', 'width', 'height', 'confidence'])
        writer.writeheader()
        writer.writerows(predictions)

    print(f"\n✅ 完成! 生成 {len(predictions)} 条记录")
    print(f"📁 CSV文件: {OUTPUT_CSV}")


def main():
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测 (字体修复版)")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # Step 0: 修复字体问题
    print("\n[Step 0] 修复环境...")
    fix_matplotlib_font()

    # Step 1: 检查路径
    print("\n[Step 1] 检查路径...")
    if not check_paths():
        print("\n❌ 路径检查失败!")
        return

    # Step 2: 训练
    print("\n[Step 2] 训练模型...")
    model_path = train()

    if model_path and Path(model_path).exists():
        # Step 3: 推理
        print("\n[Step 3] 推理...")
        predict(model_path)
        
        print("\n" + "="*70)
        print("  🎉 全部完成!")
        print("="*70)
        print(f"\n📁 输出:")
        print(f"   - CSV: {OUTPUT_CSV}")
        print(f"   - 模型: {model_path}")
        print(f"   - 曲线: runs/detect/traffic_sign/training_curves_manual.png")


if __name__ == '__main__':
    main()
