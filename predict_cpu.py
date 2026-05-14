import csv
from pathlib import Path
from ultralytics import YOLO

print('='*60)
print('YOLOv8 - CPU推理版 (解决显存不足)')
print('='*60)

# 加载模型
model_path = 'runs/detect/traffic_sign/weights/best.pt'
print(f'\n[1/3] Loading model: {model_path}')
model = YOLO(model_path)
print('✓ Model loaded')

# 测试图片
test_dir = Path('第4次实验数据及提交格式 (1)/test/images')
images = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png']])
print(f'[2/3] Found {len(images)} test images')

# 使用CPU推理，逐张处理
print('[3/3] Predicting with CPU (imgsz=480)...')
predictions = []

for i, img_path in enumerate(images, 1):
    try:
        result = model.predict(
            str(img_path),
            conf=0.001,
            save=False,
            verbose=False,
            device='cpu',      # ⭐ 使用CPU
            imgsz=480          # ⭐ 减小尺寸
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
        
        if i % 200 == 0 or i == len(images):
            print(f'   [{i}/{len(images)}] {len(predictions)} predictions so far')
            
    except Exception as e:
        print(f'   Warning: Failed on {img_path.name}: {e}')
        continue

# 保存
Path('results').mkdir(exist_ok=True)
with open('results/submission_yolov8.csv','w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['image_id','class_id','x_center','y_center','width','height','confidence'])
    writer.writeheader()
    writer.writerows(predictions)

print(f'\n✓ Done! Generated {len(predictions)} predictions')
print(f'✓ Saved to: results/submission_yolov8.csv')
