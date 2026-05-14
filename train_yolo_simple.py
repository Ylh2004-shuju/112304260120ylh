# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 简化版训练与推理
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
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"

def train():
    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8 模型")
    print("="*60)

    # 使用YOLOv8m（平衡速度和精度）
    model = YOLO('yolov8m.pt')

    # 训练模型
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
    print("\n" + "="*60)
    print("🔍 开始推理并生成提交文件")
    print("="*60)

    # 加载最佳模型
    model = YOLO(model_path)
    print(f"✅ 模型加载成功")

    # 获取所有测试图片
    test_dir = Path(TEST_DIR)
    image_paths = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
    print(f"📸 找到 {len(image_paths)} 张测试图片")

    # 推理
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

    # 处理结果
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

    # 保存CSV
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
    print("  🚦 YOLOv8 交通标志检测系统")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # Step 1: 训练
    model_path = train()

    # Step 2: 推理
    predict(model_path)

    print("\n" + "="*70)
    print("  🎉 全部完成！")
    print("="*70)


if __name__ == '__main__':
    main()
