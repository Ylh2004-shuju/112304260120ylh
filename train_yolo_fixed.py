# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 路径修复版
==================================
修复了数据集路径问题，使用绝对路径配置

作者：杨淋皓
学号：112304260120
"""

import csv
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# 路径配置（已修复，使用绝对路径）
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"

# 使用修复版的数据配置文件（包含绝对路径）
DATA_YAML = DATA_DIR / "data_fixed.yaml"  # ⭐ 关键修改！

TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"

# 模型路径
MODEL_PATH = PROJECT_ROOT / "yolov8m.pt"


def check_paths():
    """检查所有必要路径是否存在"""
    print("\n" + "="*60)
    print("🔍 检查文件和目录...")
    print("="*60)

    checks = [
        ("数据集目录", DATA_DIR),
        ("数据配置文件", DATA_YAML),
        ("训练图片", DATA_DIR / "train" / "images"),
        ("验证图片", DATA_DIR / "val" / "images"),
        ("测试图片", TEST_DIR),
        ("模型文件", MODEL_PATH),
        ("输出目录", OUTPUT_DIR),
    ]

    all_ok = True
    for name, path in checks:
        if path.exists():
            if path.is_dir():
                count = len(list(path.iterdir()))
                print(f"✅ {name}: {path} ({count} 个项目)")
            else:
                size_mb = path.stat().st_size / (1024*1024)
                print(f"✅ {name}: {path} ({size_mb:.1f} MB)")
        else:
            print(f"❌ {name}: {path} - 不存在！")
            all_ok = False

    return all_ok


def train():
    """训练模型"""
    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8 模型")
    print("="*60)

    # 检查模型是否存在
    if not MODEL_PATH.exists():
        print(f"\n❌ 模型文件不存在: {MODEL_PATH}")
        print("请先运行 download_model.py 下载模型，或手动下载 yolov8m.pt")
        print("   下载地址: https://huggingface.co/ultralytics/yolov8/resolve/main/yolov8m.pt")
        return None

    # 加载模型
    model = YOLO(str(MODEL_PATH))
    print(f"✅ 模型加载成功: {MODEL_PATH}")

    # 打印数据配置信息
    print(f"\n📊 数据集配置:")
    print(f"   配置文件: {DATA_YAML}")
    print(f"   数据根目录: {DATA_DIR}")

    # 训练模型
    results = model.train(
        data=str(DATA_YAML),      # ⭐ 使用修复版的YAML文件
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
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        save=True,
        save_period=10,
        cache=True,
        val=True,
        amp=True,
        close_mosaic=10,
    )

    best_model = 'runs/detect/traffic_sign/weights/best.pt'
    print(f"\n✅ 训练完成！最佳模型: {best_model}")
    return best_model


def predict(model_path):
    """推理并生成提交文件"""
    print("\n" + "="*60)
    print("🔍 开始推理并生成提交文件")
    print("="*60)

    model = YOLO(model_path)
    print(f"✅ 模型加载成功")

    test_dir = Path(TEST_DIR)
    
    # 检查测试目录
    if not test_dir.exists():
        print(f"❌ 测试目录不存在: {test_dir}")
        return None
    
    image_paths = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
    
    if len(image_paths) == 0:
        print(f"❌ 测试目录中没有找到图片: {test_dir}")
        return None
    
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
        writer = csv.DictWriter(f, fieldnames=['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])
        writer.writeheader()
        writer.writerows(predictions)

    print(f"\n✅ 完成！生成 {len(predictions)} 条预测记录")
    print(f"📁 提交文件: {OUTPUT_CSV}")

    return OUTPUT_CSV


def main():
    """主函数"""
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测系统（路径修复版）")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # Step 0: 检查所有路径
    print("\n[Step 0] 检查环境...")
    if not check_paths():
        print("\n❌ 环境检查失败！请确保以下文件存在:")
        print(f"   1. 数据集目录: {DATA_DIR}")
        print(f"   2. 配置文件: {DATA_YAML}")
        print(f"   3. 模型文件: {MODEL_PATH}")
        print("\n💡 解决方法:")
        print("   - 如果缺少模型，运行: python download_model.py")
        print("   - 如果缺少数据集，检查文件夹名称是否正确")
        return

    # Step 1: 训练
    print("\n[Step 1] 开始训练...")
    model_path = train()

    if model_path is None or not Path(model_path).exists():
        print("\n⚠️ 训练失败或未找到最佳模型")
        
        # 尝试使用初始模型进行推理
        if MODEL_PATH.exists():
            print(f"💡 使用初始模型进行推理: {MODEL_PATH}")
            predict(str(MODEL_PATH))
        else:
            print("❌ 无法继续，既没有训练好的模型也没有预训练模型")
        return

    # Step 2: 推理
    print("\n[Step 2] 开始推理...")
    predict(model_path)

    print("\n" + "="*70)
    print("  🎉 全部完成！")
    print("="*70)
    
    print(f"\n📁 输出文件:")
    print(f"   - 提交CSV: {OUTPUT_CSV}")
    print(f"   - 最佳模型: runs/detect/traffic_sign/weights/best.pt")
    print(f"   - 训练曲线: runs/detect/traffic_sign/results.png")
    print(f"   - 混淆矩阵: runs/detect/traffic_sign/confusion_matrix.png")


if __name__ == '__main__':
    main()
