# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 轻量版（使用YOLOv8n）
============================================
使用更小的模型（yolov8n），文件仅6MB，下载更快
适合网络不佳或显存有限的情况
"""

import csv
from pathlib import Path
from ultralytics import YOLO

# 配置路径
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
DATA_YAML = DATA_DIR / "data.yaml"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / 'submission_yolov8n.csv'

# 使用轻量级模型（仅6MB）
MODEL_NAME = 'yolov8n.pt'  # nano版本，最小


def train():
    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8n 模型（轻量版）")
    print("="*60)
    print("⚠️  注意: 使用nano版本（参数量3.2M），速度更快但精度略低")
    print("   如需更高精度，请使用 train_yolo_fix_network.py (yolov8m)\n")

    # 使用YOLOv8n（nano版本，最小最快）
    model = YOLO(MODEL_NAME)

    results = model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=32,  # 小模型可以用更大的batch
        patience=20,
        device=0,
        workers=4,
        name='traffic_sign_nano',
        exist_ok=True,
        verbose=True,
        seed=42,
        pretrained=True,
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        mosaic=1.0,
        mixup=0.0,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        save=True,
        cache=True,
        val=True,
        amp=True,
        close_mosaic=10,
    )

    best_model = 'runs/detect/traffic_sign_nano/weights/best.pt'
    print(f"\n✅ 训练完成！最佳模型: {best_model}")
    return best_model


def predict(model_path):
    print("\n" + "="*60)
    print("🔍 开始推理并生成提交文件")
    print("="*60)

    model = YOLO(model_path)
    print(f"✅ 模型加载成功")

    test_dir = Path(TEST_DIR)
    image_paths = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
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
    print("="*70)
    print("  🚦 YOLOv8 交通标志检测 - 轻量版 (Nano)")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)
    print("\n💡 本版本特点:")
    print("   ✅ 模型极小 (6MB vs 50MB)")
    print("   ✅ 训练速度快 (2-3倍)")
    print("   ⚠️  精度略低 (mAP可能低5-10%)")
    print("   💾 推荐场景: 网络差/显存小/快速测试\n")

    # Step 1: 训练
    model_path = train()

    # Step 2: 推理
    if Path('runs/detect/traffic_sign_nano/weights/best.pt').exists():
        predict('runs/detect/traffic_sign_nano/weights/best.pt')
    else:
        predict(MODEL_NAME)

    print("\n" + "="*70)
    print("  🎉 全部完成！")
    print("="*70)
    print(f"\n📁 输出文件: {OUTPUT_CSV}")
    print("📊 模型位置: runs/detect/traffic_sign_nano/weights/")


if __name__ == '__main__':
    main()
