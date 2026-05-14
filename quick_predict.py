import csv
from pathlib import Path
from ultralytics import YOLO

print('='*60)
print('YOLOv8 - 仅推理模式')
print('='*60)

# 加载已有模型
model_path = 'runs/detect/traffic_sign/weights/best.pt'
print(f'\n[1/3] 加载模型: {model_path}')
model = YOLO(model_path)
print('✓ 模型加载成功')

# 测试集
test_dir = Path('第4次实验数据及提交格式 (1)/test/images')
images = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png']])
print(f'[2/3] 找到 {len(images)} 张测试图片')

# 推理
print('[3/3] 正在推理...')
results = model.predict(source=[str(p) for p in images], conf=0.001, save=False, verbose=False)

# 保存结果
predictions = []
for r in results:
    if r.boxes is None: continue
    for box in r.boxes:
        xc, yc, w, h = box.xywhn[0].tolist()
        predictions.append({
            'image_id': Path(r.path).name,
            'class_id': int(box.cls[0]),
            'x_center': round(xc,6),
            'y_center': round(yc,6),
            'width': round(w,6),
            'height': round(h,6),
            'confidence': round(float(box.conf[0]),6)
        })

Path('results').mkdir(exist_ok=True)
with open('results/submission_yolov8.csv','w',newline='',encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['image_id','class_id','x_center','y_center','width','height','confidence'])
    w.writeheader()
    w.writerows(predictions)

print(f'✓ 完成! 生成 {len(predictions)} 条预测')
print(f'✓ 文件: results/submission_yolov8.csv')
