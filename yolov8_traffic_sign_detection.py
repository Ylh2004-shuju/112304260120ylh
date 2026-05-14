# -*- coding: utf-8 -*-
"""
交通标志检测 - YOLOv8 完整解决方案
========================================
基于Ultralytics YOLOv8的交通标志检测模型

功能：
1. 使用YOLOv8训练交通标志检测模型
2. 在测试集上进行推理
3. 生成符合Kaggle提交格式的CSV文件

作者：杨淋皓
学号：112304260120
"""

import os
import sys
import csv
import argparse
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"

def check_dependencies():
    """检查并安装必要的依赖"""
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics YOLO 已安装")
        return True
    except ImportError:
        print("❌ Ultralytics 未安装，正在安装...")
        os.system("pip install ultralytics -q")
        print("✅ Ultralytics 安装完成")
        return True


def train_model(data_yaml_path, epochs=100, imgsz=640, batch=16, model_size='m'):
    """
    训练YOLOv8模型

    参数：
    - data_yaml_path: 数据集配置文件路径
    - epochs: 训练轮数
    - imgsz: 输入图像大小
    - batch: 批次大小
    - model_size: 模型大小 (n/s/m/l/x)
    """
    from ultralytics import YOLO

    print("\n" + "="*60)
    print("🚀 开始训练 YOLOv8 交通标志检测模型")
    print("="*60)

    # 选择预训练模型
    model_name = f'yolov8{model_size}.pt'
    print(f"\n📦 使用预训练模型: {model_name}")
    print(f"📊 训练参数:")
    print(f"   - Epochs: {epochs}")
    print(f"   - Image Size: {imgsz}")
    print(f"   - Batch Size: {batch}")
    print(f"   - Model Size: {model_size}")

    # 加载预训练模型
    model = YOLO(model_name)

    # 开始训练
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=20,                    # Early stopping耐心值
        save=True,                      # 保存检查点
        save_period=10,                 # 每10个epoch保存一次
        cache=True,                     # 缓存图像以加速训练
        device=0,                       # 使用GPU（如果可用）
        workers=4,                      # 数据加载线程数
        optimizer='auto',               # 自动选择优化器
        lr0=0.01,                      # 初始学习率
        lrf=0.01,                      # 最终学习率因子
        momentum=0.937,                # SGD动量
        weight_decay=0.0005,           # 权重衰减
        warmup_epochs=3,               # 预热epoch数
        warmup_momentum=0.8,           # 预热动量
        warmup_bias_lr=0.1,            # 预热偏置学习率
        box=7.5,                       # box loss权重
        cls=0.5,                       # cls loss权重
        dfl=1.5,                       # dfl loss权重
        mosaic=1.0,                    # Mosaic增强概率
        mixup=0.0,                     # MixUp增强概率
        copy_paste=0.0,                # Copy-paste增强
        degrees=10.0,                  # 旋转角度范围
        translate=0.1,                 # 平移范围
        scale=0.5,                     # 缩放范围
        shear=2.0,                     # 剪切角度
        perspective=0.0,               # 透视变换
        flipud=0.0,                    # 上下翻转概率
        fliplr=0.5,                    # 左右翻转概率
        hsv_h=0.015,                   # HSV色调增强
        hsv_s=0.7,                     # HSV饱和度增强
        hsv_v=0.4,                     # HSV明度增强
        name='traffic_sign_detect',     # 实验名称
        exist_ok=True,                  # 覆盖已存在的实验
        pretrained=True,                # 使用预训练权重
        verbose=True,                   # 详细输出
        seed=42,                        # 随机种子
        deterministic=True,             # 确定性训练
        single_cls=False,               # 多类别检测
        rect=False,                     # 矩形训练
        cos_lr=True,                    # 余弦学习率调度
        close_mosaic=10,               # 最后10个epoch关闭mosaic
        resume=None,                    # 不恢复训练
        amp=True,                       # 自动混合精度训练
        fraction=1.0,                   # 使用全部数据
        profile=False,                  # 不 profiling
        freeze=None,                    # 不冻结层
        multi_scale=False,              # 多尺度训练
        overlap_mask=True,              # 掩码重叠
        mask_ratio=4,                   # 掩码下采样比例
        dropout=0.0,                    # 使用默认dropout
        val=True,                       # 进行验证
        split=val,                      # 验证集划分
    )

    print("\n✅ 训练完成！")

    # 返回最佳模型路径
    best_model_path = Path('runs/detect/traffic_sign_detect/weights/best.pt')
    if best_model_path.exists():
        print(f"🎯 最佳模型保存在: {best_model_path}")
        return str(best_model_path)
    else:
        print("⚠️ 未找到最佳模型，使用最后一个checkpoint")
        last_model_path = Path('runs/detect/traffic_sign_detect/weights/last.pt')
        return str(last_model_path)


def generate_submission(model_path, test_dir, output_csv, conf_threshold=0.001):
    """
    使用训练好的模型在测试集上推理并生成提交CSV

    参数：
    - model_path: 训练好的模型路径
    - test_dir: 测试图片目录
    - output_csv: 输出CSV文件路径
    - conf_threshold: 置信度阈值
    """
    from ultralytics import YOLO

    print("\n" + "="*60)
    print("🔍 开始在测试集上进行推理")
    print("="*60)

    # 加载模型
    print(f"\n📦 加载模型: {model_path}")
    model = YOLO(model_path)

    # 获取所有测试图片
    test_dir = Path(test_dir)
    image_paths = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])

    print(f"📸 找到 {len(image_paths)} 张测试图片")
    print(f"🎚️ 置信度阈值: {conf_threshold}")

    # 创建输出CSV
    output_path = Path(output_csv)
    predictions = []

    print("\n⏳ 正在推理...")

    # 批量推理
    results = model.predict(
        source=[str(p) for p in image_paths],
        conf=conf_threshold,
        save=False,
        verbose=False,
        device=0,
        imgsz=640,
        augment=True,           # 测试时增强
        agnostic_nms=False,   # 类别无关NMS
        classes=None,          # 检测所有类别
        retina_masks=False,
        embedder=None
    )

    # 处理结果
    for result in results:
        image_id = Path(result.path).name

        if result.boxes is None:
            continue

        for box in result.boxes:
            # 获取归一化的边界框坐标 (x_center, y_center, width, height)
            x_center, y_center, width, height = box.xywhn[0].tolist()

            # 获取类别ID和置信度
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

    # 写入CSV文件
    print(f"\n💾 写入提交文件: {output_path}")
    with output_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence']
        )
        writer.writeheader()
        writer.writerows(predictions)

    print(f"✅ 完成！共生成 {len(predictions)} 条预测记录")
    print(f"📁 提交文件保存在: {output_path}")

    return output_path


def validate_model(model_path, data_yaml):
    """验证模型性能"""
    from ultralytics import YOLO

    print("\n" + "="*60)
    print("📊 验证模型性能")
    print("="*60)

    model = YOLO(model_path)
    results = model.val(data=data_yaml, split='val', conf=0.001, iou=0.6)

    print(f"\n📈 验证结果:")
    print(f"   mAP@0.5: {results.box.map50:.4f}")
    print(f"   mAP@0.5:0.95: {results.box.map:.4f}")

    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8 交通标志检测')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['train', 'predict', 'full'],
                       help='运行模式: train(仅训练), predict(仅预测), full(完整流程)')
    parser.add_argument('--data', type=str, default=str(DATA_DIR / 'data.yaml'),
                       help='数据集配置文件路径')
    parser.add_argument('--test-dir', type=str, default=str(DATA_DIR / 'test' / 'images'),
                       help='测试图片目录')
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'results' / 'submission_yolov8.csv'),
                       help='输出CSV文件路径')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640, help='输入图像大小')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--model-size', type=str, default='m',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='模型大小')
    parser.add_argument('--conf', type=float, default=0.001, help='置信度阈值')
    parser.add_argument('--model-path', type=str, default=None,
                       help='已有模型路径（跳过训练）')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测系统")
    print("="*70)
    print(f"  👤 作者: 杨淋皓 | 🆔 学号: 112304260120")
    print(f"  📅 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    # 检查依赖
    check_dependencies()

    # 确保输出目录存在
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode in ['train', 'full']:
        # 训练模型
        if args.model_path and Path(args.model_path).exists():
            model_path = args.model_path
            print(f"\n使用已有模型: {model_path}")
        else:
            model_path = train_model(
                data_yaml_path=args.data,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                model_size=args.model_size
            )

        # 验证模型
        validate_model(model_path, args.data)

    if args.mode in ['predict', 'full']:
        # 生成提交文件
        if not args.model_path:
            # 尝试找到最佳模型
            default_model = 'runs/detect/traffic_sign_detect/weights/best.pt'
            if Path(default_model).exists():
                model_path = default_model
            else:
                print("❌ 未找到训练好的模型！请先运行训练或指定--model-path参数")
                sys.exit(1)
        else:
            model_path = args.model_path

        generate_submission(
            model_path=model_path,
            test_dir=args.test_dir,
            output_csv=args.output,
            conf_threshold=args.conf
        )

    print("\n" + "="*70)
    print("  ✅ 所有任务完成！")
    print("="*70)


if __name__ == '__main__':
    main()
