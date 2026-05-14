# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 网络问题修复版
========================================
自动处理模型下载失败的问题，支持多源下载
"""

import os
import sys
import csv
from pathlib import Path
from urllib.request import urlretrieve
import urllib.error

# 配置路径
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
DATA_YAML = DATA_DIR / "data.yaml"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"

# 模型配置
MODEL_NAME = 'yolov8m.pt'
MODEL_PATH = PROJECT_ROOT / MODEL_NAME


def download_model_with_retry():
    """
    多源下载模型，自动重试和切换镜像源
    """
    print("\n" + "="*60)
    print("📦 准备下载/加载 YOLOv8 预训练模型")
    print("="*60)

    # 检查本地是否已有模型
    if MODEL_PATH.exists():
        print(f"\n✅ 发现本地模型: {MODEL_PATH}")
        print("   跳过下载，直接使用")
        return str(MODEL_PATH)

    # 多个下载源（按优先级排序）
    download_sources = [
        # 1. HuggingFace 镜像（国内可访问）
        {
            'name': 'HuggingFace Mirror',
            'url': f'https://huggingface.co/ultralytics/yolov8/resolve/main/{MODEL_NAME}',
            'description': 'HuggingFace镜像（推荐）'
        },
        # 2. Ultralytics 官方源
        {
            'name': 'Ultralytics Official',
            'url': f'https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}',
            'description': '官方GitHub源'
        },
        # 3. 备用源1：ModelScope
        {
            'name': 'ModelScope',
            'url': f'https://modelscope.cn/models/ultralytics/yolov8/resolve/master/{MODEL_NAME}',
            'description': '魔搭社区'
        },
        # 4. 备用源2：Gitee镜像
        {
            'name': 'Gitee Mirror',
            'url': f'https://gitee.com/PaddlePaddle/PaddleDetection/raw/release/2.7/demo_utils/{MODEL_NAME}',
            'description': 'Gitee镜像'
        },
    ]

    print(f"\n🔍 本地未找到模型，开始尝试下载...")
    print(f"   目标文件: {MODEL_NAME} (约50MB)")

    for i, source in enumerate(download_sources, 1):
        print(f"\n{'='*60}")
        print(f"📍 尝试第 {i}/{len(download_sources)} 个来源: {source['name']}")
        print(f"   {source['description']}")
        print(f"   URL: {source['url'][:80]}...")

        try:
            print(f"\n⏳ 正在下载...")
            
            # 使用urlretrieve下载，显示进度
            def progress_hook(count, block_size, total_size):
                if total_size > 0:
                    percent = count * block_size * 100 // total_size
                    downloaded_mb = (count * block_size) / (1024*1024)
                    total_mb = total_size / (1024*1024)
                    sys.stdout.write(f'\r   进度: {percent}% ({downloaded_mb:.1f}MB / {total_mb:.1f}MB)')
                    sys.stdout.flush()

            urlretrieve(
                source['url'],
                str(MODEL_PATH),
                reporthook=progress_hook
            )

            print(f"\n\n✅ 下载成功！")
            print(f"   来源: {source['name']}")
            print(f"   保存位置: {MODEL_PATH}")

            # 验证文件大小
            file_size = MODEL_PATH.stat().st_size / (1024*1024)
            print(f"   文件大小: {file_size:.1f} MB")

            return str(MODEL_PATH)

        except urllib.error.URLError as e:
            print(f"\n❌ 下载失败: {e.reason}")
            print(f"   尝试下一个来源...")
            continue

        except Exception as e:
            print(f"\n❌ 发生错误: {str(e)}")
            print(f"   尝试下一个来源...")
            continue

    # 所有源都失败了
    print(f"\n{'='*60}")
    print("❌ 所有下载源都失败了！")
    print("="*60)
    
    print("\n💡 请尝试以下手动解决方法：\n")
    
    print("方法1: 使用代理或VPN后重新运行此脚本")
    print("方法2: 手动下载模型文件（见下方说明）")
    print("方法3: 使用手机热点或其他网络环境\n")
    
    return None


def manual_download_guide():
    """打印手动下载指南"""
    print("\n" + "="*70)
    print("📖 手动下载指南")
    print("="*70)

    print("""
请按照以下步骤手动下载模型：

【步骤1】选择一个下载链接：

  方式A - HuggingFace（推荐，通常可访问）:
    https://huggingface.co/ultralytics/yolov8/resolve/main/yolov8m.pt

  方式B - 如果你有VPN/代理:
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt

  方式C - 使用百度网盘等工具分享的链接（需要搜索）

【步骤2】下载完成后:

  将 yolov8m.pt 文件放到以下位置:
  
  d:\\机器学习实验3\\yolov8m.pt

  或者直接放到本脚本所在的目录

【步骤3】验证文件:

  确保文件大小约 48-55 MB

【步骤4】重新运行:

  python train_yolo_simple.py

程序会自动检测到本地模型并跳过下载。
""")

    print("="*70)


def train(model_path):
    """训练模型"""
    from ultralytics import YOLO

    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8 模型")
    print("="*60)

    model = YOLO(str(model_path))
    print(f"✅ 模型加载成功")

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
    """推理并生成提交文件"""
    from ultralytics import YOLO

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
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测系统（网络修复版）")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # Step 1: 获取模型（自动下载或使用本地）
    model_path = download_model_with_retry()

    if model_path is None:
        # 下载失败，显示手动下载指南
        manual_download_guide()
        
        print("\n❌ 无法继续，请先手动下载模型文件！")
        print("   下载完成后再运行此脚本即可。\n")
        return

    # Step 2: 训练
    train(model_path)

    # Step 3: 推理
    best_model = 'runs/detect/traffic_sign/weights/best.pt'
    if Path(best_model).exists():
        predict(best_model)
    else:
        print(f"⚠️ 未找到训练好的模型: {best_model}")
        print("   使用初始模型进行推理...")
        predict(model_path)

    print("\n" + "="*70)
    print("  🎉 全部完成！")
    print("="*70)


if __name__ == '__main__':
    main()
