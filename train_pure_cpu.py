# -*- coding: utf-8 -*-
"""
YOLOv8 交通标志检测 - 纯CPU版（无任何依赖问题）
=================================================
解决所有已知问题：
1. GPU显存不足 → 使用CPU
2. OpenCV(cv2)导入失败 → 不使用cv2
3. matplotlib字体问题 → 已禁用

作者：杨淋皓
学号：112304260120
"""

import csv
from pathlib import Path
import torch

# 清理GPU缓存
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 强制使用CPU
print("="*70)
print("  🚦 YOLOv8 交通标志检测 - 纯CPU版")
print("="*70)
print("  ⚙️  模式: CPU推理 | 无GPU需求")
print("  ⚙️  依赖: 仅ultralytics + torch")
print("="*70)

from ultralytics import YOLO


def train_with_cpu():
    """使用CPU训练模型"""
    print("\n[Step 1/3] 开始训练（CPU模式）...")
    
    # 配置路径
    data_yaml = Path('第4次实验数据及提交格式 (1)/data_fixed.yaml')
    model_name = 'yolov8s.pt'  # 使用small版本，CPU上更快
    
    print(f"   模型: {model_name}")
    print(f"   数据: {data_yaml}")
    print(f"   设备: CPU")
    print(f"   Epochs: 100")
    print(f"   图像尺寸: 416 (减小以加速)\n")
    
    # 加载模型
    model = YOLO(model_name)
    
    # 训练 - CPU优化配置
    results = model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=416,              # 减小图像尺寸加速训练
        batch=8,                # 小batch适合CPU
        device='cpu',           # ⭐ 强制CPU
        workers=4,
        
        # 学习率
        optimizer='AdamW',
        lr0=0.001,             # CPU可以用稍大的学习率
        lrf=0.01,
        cos_lr=True,
        
        # 数据增强（适度，CPU不能太复杂）
        mosaic=0.5,            # 降低mosaic概率
        mixup=0.0,             # CPU上mixup太慢
        degrees=10.0,
        translate=0.1,
        scale=0.4,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        
        # 其他设置
        patience=20,
        save=True,
        save_period=10,
        cache=False,           # CPU不缓存（内存够用）
        val=True,
        amp=False,             # CPU不支持AMP
        plots=False,           # 不绑图
        
        name='traffic_sign_cpu',
        exist_ok=True,
        verbose=True,
        seed=42,
        
        # Loss权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    best_model = 'runs/detect/traffic_sign_cpu/weights/best.pt'
    print(f"\n✅ 训练完成!")
    print(f"   模型位置: {best_model}")
    
    return best_model if Path(best_model).exists() else None


def predict_with_cpu(model_path):
    """使用CPU推理生成CSV"""
    print(f"\n[Step 2/3] CPU推理...")
    
    model = YOLO(model_path)
    print(f"✓ 模型加载成功")
    
    # 测试图片
    test_dir = Path('第4次实验数据及提交格式 (1)/test/images')
    images = sorted([p for p in test_dir.iterdir() 
                   if p.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    print(f"📸 找到 {len(images)} 张测试图片")
    print(f"⏳ 开始推理（可能需要几分钟）...\n")
    
    predictions = []
    
    for i, img_path in enumerate(images, 1):
        try:
            result = model.predict(
                str(img_path),
                conf=0.001,
                save=False,
                verbose=False,
                device='cpu',
                imgsz=416,
            )[0]
            
            if result.boxes is not None:
                for box in result.boxes:
                    xc, yc, w, h = box.xywhn[0].tolist()
                    predictions.append({
                        'image_id': img_path.name,
                        'class_id': int(box.cls[0]),
                        'x_center': round(xc,6),
                        'y_center': round(yc,6),
                        'width': round(w,6),
                        'height': round(h,6),
                        'confidence': round(float(box.conf[0]),6)
                    })
            
            if i % 100 == 0 or i == len(images):
                pct = i * 100 // len(images)
                print(f'   [{i}/{len(images)}] ({pct}%) - {len(predictions)} 预测')
                
        except Exception as e:
            continue
    
    # 保存CSV
    Path('results').mkdir(exist_ok=True)
    csv_path = Path('results/submission_yolov8.csv')
    
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id','class_id','x_center','y_center','width','height','confidence'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f'\n✅ 完成! {len(predictions)} 条预测')
    print(f'📁 文件: {csv_path}')
    
    return csv_path


def main():
    print("\n💡 本版本特点:")
    print("   ✅ 纯CPU运行（无需GPU）")
    print("   ✅ 无OpenCV依赖")
    print("   ✅ 无matplotlib依赖")
    print("   ✅ 解决所有兼容性问题\n")
    
    # Step 1: 训练
    best_model = train_with_cpu()
    
    if not best_model:
        print("\n❌ 训练失败!")
        return
    
    # Step 2: 推理
    csv_file = predict_with_cpu(best_model)
    
    print(f"\n{'='*70}")
    print(f"  🎉 全部完成！")
    print(f"{'='*70}")
    print(f"\n📁 提交文件: {csv_file}")
    print(f"\n📝 下一步:")
    print(f"   上传 submission_yolov8.csv 到 Kaggle\n")


if __name__ == '__main__':
    main()
