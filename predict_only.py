# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 仅推理版（不训练）
============================================
使用已有的训练好的模型直接生成提交CSV

作者：杨淋皓
学号：112304260120
"""

import csv
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"

# 已训练好的模型（选择最佳模型）
BEST_MODEL = PROJECT_ROOT / "runs" / "detect" / "traffic_sign" / "weights" / "best.pt"


def check_model():
    """检查模型是否存在"""
    print("\n" + "="*60)
    print("🔍 检查训练好的模型...")
    print("="*60)

    if BEST_MODEL.exists():
        size_mb = BEST_MODEL.stat().st_size / (1024*1024)
        print(f"✅ 找到最佳模型: {BEST_MODEL}")
        print(f"   文件大小: {size_mb:.1f} MB")
        return True
    else:
        print(f"❌ 未找到最佳模型: {BEST_MODEL}")
        
        # 尝试找其他可用的模型
        last_model = BEST_MODEL.parent / "last.pt"
        if last_model.exists():
            print(f"💡 但找到了 last.pt，可以使用它")
            return "last"
        
        print("\n请先运行训练脚本！")
        return False


def predict_only(model_path):
    """
    仅推理 - 使用已有模型在测试集上预测并生成CSV
    
    不需要重新训练！直接生成提交文件
    """
    print("\n" + "="*70)
    print("  🔍 YOLOv8 交通标志检测 - 仅推理模式")
    print("="*70)
    print("  ⚠️  注意: 跳过训练，使用已有模型")
    print("="*70)

    # 加载模型
    print(f"\n📦 加载模型: {model_path}")
    
    try:
        model = YOLO(str(model_path))
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None

    # 检查测试集
    test_dir = Path(TEST_DIR)
    if not test_dir.exists():
        print(f"❌ 测试集目录不存在: {test_dir}")
        return None

    # 获取所有测试图片
    image_paths = sorted([p for p in test_dir.iterdir() 
                         if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
    
    if len(image_paths) == 0:
        print(f"❌ 测试集中没有图片: {test_dir}")
        return None

    print(f"\n📸 测试集信息:")
    print(f"   目录: {test_dir}")
    print(f"   图片数量: {len(image_paths)}")

    # 开始推理
    print(f"\n⏳ 开始推理...")
    print(f"   置信度阈值: 0.001 (保留所有预测)")
    print(f"   图像尺寸: 640x640")
    print(f"   测试时增强: 开启\n")

    predictions = []
    
    # 批量推理
    results = model.predict(
        source=[str(p) for p in image_paths],
        conf=0.001,           # 低阈值，保留所有预测
        save=False,           # 不保存图片
        verbose=False,        # 不显示详细输出
        device=0,             # GPU
        imgsz=640,            # 图像大小
        augment=True,         # 测试时增强（提升精度）
        agnostic_nms=False,   # 类别相关NMS
    )

    # 处理结果
    print("📊 正在处理结果...")
    
    for idx, result in enumerate(results, 1):
        image_id = Path(result.path).name
        
        if result.boxes is None:
            continue
        
        for box in result.boxes:
            # YOLO格式: x_center, y_center, width, height (归一化)
            x_center, y_center, width, height = box.xywhn[0].tolist()
            
            # 类别和置信度
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            
            predictions.append({
                'image_id': image_id,
                'class_id': class_id,
                'x_center': round(x_center, 6),
                'y_center': round(y_center, 6),
                'width': round(width, 6),
                'height': round(height, 6),
                'confidence': round(confidence, 6)
            })
        
        # 显示进度
        if idx % 100 == 0 or idx == len(image_paths):
            print(f"   进度: {idx}/{len(image_paths)} ({idx*100//len(image_paths)}%)")

    # 保存CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with OUTPUT_CSV.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f, 
            fieldnames=['image_id', 'class_id', 'x_center', 'y_center', 
                       'width', 'height', 'confidence']
        )
        writer.writeheader()
        writer.writerows(predictions)

    # 统计信息
    print(f"\n{'='*70}")
    print(f"  ✅ 推理完成！")
    print(f"{'='*70}")
    print(f"\n📈 统计信息:")
    print(f"   总预测数: {len(predictions)}")
    print(f"   图片数: {len(image_paths)}")
    
    if predictions:
        # 统计各类别数量
        class_counts = {}
        for pred in predictions:
            cid = pred['class_id']
            class_counts[cid] = class_counts.get(cid, 0) + 1
        
        print(f"\n   各类别检测数量:")
        # 类别名称映射
        class_names = {
            0: 'Green Light', 1: 'Red Light',
            2: 'Speed Limit 10', 3: 'Speed Limit 100',
            4: 'Speed Limit 110', 5: 'Speed Limit 120',
            6: 'Speed Limit 20', 7: 'Speed Limit 30',
            8: 'Speed Limit 40', 9: 'Speed Limit 50',
            10: 'Speed Limit 60', 11: 'Speed Limit 70',
            12: 'Speed Limit 80', 13: 'Speed Limit 90',
            14: 'Stop'
        }
        
        for cid in sorted(class_counts.keys()):
            name = class_names.get(cid, f'Class_{cid}')
            count = class_counts[cid]
            print(f"      [{cid:2d}] {name:20s}: {count:4d} 个")
    
    print(f"\n📁 输出文件:")
    print(f"   CSV路径: {OUTPUT_CSV}")
    print(f"   文件大小: {OUTPUT_CSV.stat().st_size / 1024:.1f} KB")
    
    return OUTPUT_CSV


def show_csv_preview(csv_path, num_rows=10):
    """显示CSV文件预览"""
    print(f"\n📄 CSV 文件预览 (前{num_rows}行):")
    print("-" * 80)
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
        print(f"列名: {', '.join(headers)}")
        print("-" * 80)
        
        for i, row in enumerate(reader):
            if i >= num_rows:
                break
            print(f"{i+1:3d}. {row[0][:30]:30s} | 类别:{row[1]:2s} | 置信度:{float(row[6]):.4f}")
    
    print("-" * 80)


def main():
    """主函数 - 仅推理，不训练"""
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测 - 推理模式")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)
    print("\n💡 本模式跳过训练，直接使用已有模型进行推理")
    print("   适合场景: 模型已训练完成，只需生成提交文件\n")

    # Step 1: 检查模型
    model_status = check_model()
    
    if model_status == False:
        print("\n❌ 没有可用的模型！")
        print("   请先运行训练: python train_yolo_fontfix.py")
        return
    
    # 选择使用哪个模型
    if model_status == "last":
        model_to_use = BEST_MODEL.parent / "last.pt"
        print(f"\n⚠️  使用 last.pt (非最佳模型)")
    else:
        model_to_use = BEST_MODEL
        print(f"\n✅ 使用 best.pt (最佳模型)")

    # Step 2: 推理
    result_csv = predict_only(str(model_to_use))
    
    if result_csv and result_csv.exists():
        # Step 3: 显示预览
        show_csv_preview(result_csv, num_rows=15)
        
        print(f"\n{'='*70}")
        print(f"  🎉 完成！可以直接提交到Kaggle了")
        print(f"{'='*70}")
        print(f"\n📝 提交步骤:")
        print(f"   1. 访问Kaggle比赛页面")
        print(f"   2. 点击 'Submit Predictions'")
        print(f"   3. 上传文件: {result_csv}")
        print(f"   4. 查看评分结果")
        print()


if __name__ == '__main__':
    main()
