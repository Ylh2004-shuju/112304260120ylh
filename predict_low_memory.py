# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 低内存版推理
=====================================
解决GPU显存不足问题（CUDA out of memory）

解决方案：
1. 使用CPU推理（推荐，稳定）
2. 减小图像尺寸
3. 逐张图片处理
4. 清理显存缓存

作者：杨淋皓
学号：112304260120
"""

import csv
import gc
from pathlib import Path
import torch

# 在导入ultralytics之前清理GPU缓存
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"🔧 GPU: {torch.cuda.get_device_name(0)}")
    print(f"   显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

from ultralytics import YOLO

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
TEST_DIR = DATA_DIR / "test" / "images"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "submission_yolov8.csv"
BEST_MODEL = PROJECT_ROOT / "runs" / "detect" / "traffic_sign" / "weights" / "best.pt"


def get_device():
    """自动选择最佳设备"""
    if torch.cuda.is_available():
        # 检查可用显存
        free_mem = torch.cuda.mem_get_info()[0] / (1024**3)
        total_mem = torch.cuda.mem_get_info()[1] / (1024**3)
        
        print(f"\n💾 GPU显存状态:")
        print(f"   总容量: {total_mem:.2f} GB")
        print(f"   可用: {free_mem:.2f} GB")
        
        if free_mem > 2.0:  # 至少需要2GB可用显存
            print("   ✅ 使用GPU推理")
            return 0  # GPU设备ID
        else:
            print("   ⚠️ GPU显存不足，改用CPU")
            return 'cpu'
    else:
        print("\n💻 未检测到GPU，使用CPU推理")
        return 'cpu'


def predict_low_memory(device='cpu'):
    """
    低内存版推理 - 逐张图片处理
    
    参数：
    - device: 'cpu' 或 0 (GPU)
    """
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测 - 低内存版推理")
    print("="*70)
    
    # Step 1: 加载模型
    print(f"\n[1/4] 加载模型...")
    print(f"   模型路径: {BEST_MODEL}")
    print(f"   推理设备: {device}")
    
    try:
        model = YOLO(str(BEST_MODEL))
        print("   ✅ 模型加载成功")
    except Exception as e:
        print(f"   ❌ 模型加载失败: {e}")
        return None

    # Step 2: 获取测试图片列表
    print(f"\n[2/4] 扫描测试集...")
    test_dir = Path(TEST_DIR)
    
    if not test_dir.exists():
        print(f"   ❌ 测试目录不存在: {TEST_DIR}")
        return None
    
    image_paths = sorted([p for p in test_dir.iterdir() 
                         if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
    
    total_images = len(image_paths)
    print(f"   ✅ 找到 {total_images} 张测试图片")

    # Step 3: 逐张推理（节省内存）
    print(f"\n[3/4] 开始推理...")
    print(f"   ⚙️  模式: 逐张处理 (低内存)")
    print(f"   📐 图像尺寸: 480x480 (减小以节省显存)")
    print(f"   🎚️ 置信度阈值: 0.001\n")
    
    predictions = []
    
    for idx, img_path in enumerate(image_paths, 1):
        try:
            # 单张图片推理
            results = model.predict(
                source=str(img_path),
                conf=0.001,
                save=False,
                verbose=False,
                device=device,
                imgsz=480,           # ⭐ 减小图像尺寸 (640→480)
                augment=False,       # 关闭测试时增强（省内存）
                half=False,          # 不使用半精度（CPU上更慢）
            )
            
            # 处理结果
            result = results[0]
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
            
            # 显示进度
            if idx % 100 == 0 or idx == total_images:
                progress = idx * 100 // total_images
                print(f"   进度: [{idx}/{total_images}] ({progress}%) - 已生成 {len(predictions)} 条预测")
            
            # 定期清理内存（每50张）
            if idx % 50 == 0:
                gc.collect()
                if device != 'cpu' and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"   ⚠️ 图片处理失败 [{img_path.name}]: {e}")
            continue

    # 最终清理
    gc.collect()
    if device != 'cpu' and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 4: 保存CSV
    print(f"\n[4/4] 保存结果...")
    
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
    
    print(f"\n📊 统计信息:")
    print(f"   处理图片: {total_images} 张")
    print(f"   预测数量: {len(predictions)} 条")
    print(f"   平均每张: {len(predictions)/max(total_images,1):.1f} 个目标")
    
    if predictions:
        # 各类别统计
        class_counts = {}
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
        
        for pred in predictions:
            cid = pred['class_id']
            class_counts[cid] = class_counts.get(cid, 0) + 1
        
        print(f"\n📈 各类别检测数量:")
        for cid in sorted(class_counts.keys()):
            name = class_names.get(cid, f'Class_{cid}')
            count = class_counts[cid]
            bar = '█' * min(count // 10, 20)  # 简单柱状图
            print(f"      [{cid:2d}] {name:20s}: {count:4d} {bar}")

    file_size = OUTPUT_CSV.stat().st_size / 1024
    print(f"\n📁 输出文件:")
    print(f"   路径: {OUTPUT_CSV}")
    print(f"   大小: {file_size:.1f} KB")
    
    return OUTPUT_CSV


def main():
    """主函数"""
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测系统")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # 自动选择设备
    device = get_device()
    
    # 运行低内存推理
    csv_path = predict_low_memory(device=device)
    
    if csv_path and Path(csv_path).exists():
        print(f"\n{'='*70}")
        print(f"  🎉 成功！可以直接提交到Kaggle了")
        print(f"{'='*70}")
        print(f"\n📝 下一步:")
        print(f"   1. 访问Kaggle比赛页面")
        print(f"   2. 点击 Submit Predictions")
        print(f"   3. 上传文件: {csv_path}")
        print()


if __name__ == '__main__':
    main()
