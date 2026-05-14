# -*- coding: utf-8 -*-
"""
模型下载工具 - 自动下载YOLOv8模型
"""
import sys
import os
from pathlib import Path


def download_with_requests():
    """使用requests库下载"""
    try:
        import requests
        
        print("\n[Download] Trying requests library...")
        
        url = "https://huggingface.co/ultralytics/yolov8/resolve/main/yolov8m.pt"
        save_path = Path(__file__).parent / "yolov8m.pt"
        
        print(f"   Target: {save_path}")
        print(f"   Source: HuggingFace Mirror")
        
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if total_size > 0:
                        percent = (downloaded * 100) // total_size
                        mb_downloaded = downloaded / (1024*1024)
                        mb_total = total_size / (1024*1024)
                        sys.stdout.write(f'\r   Progress: {percent}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB)')
                        sys.stdout.flush()
        
        file_size = save_path.stat().st_size / (1024*1024)
        print(f"\n\n[SUCCESS] Download completed!")
        print(f"   File size: {file_size:.1f} MB")
        print(f"   Location: {save_path}")
        
        return True
        
    except ImportError:
        print("[ERROR] requests not installed")
        return False
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        return False


def check_model_exists():
    """Check if model already exists locally"""
    model_path = Path(__file__).parent / "yolov8m.pt"
    
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024*1024)
        print(f"\n[OK] Found local model: {model_path}")
        print(f"   Size: {size_mb:.1f} MB")
        print("   Skipping download!")
        return True
    
    return False


def main():
    print("=" * 70)
    print("  YOLOv8 Model Download Tool")
    print("=" * 70)
    
    if check_model_exists():
        print("\n[INFO] You can now run training:")
        print("   python train_yolo_simple.py\n")
        return
    
    print("\n[INFO] Model not found locally, starting download...")
    
    if download_with_requests():
        print("\n[DONE] Model ready!")
        print("[NEXT] Run training:")
        print("   python train_yolo_simple.py\n")
        return
    
    print("\n" + "=" * 70)
    print("[FAIL] Auto-download failed! Please download manually")
    print("=" * 70)
    
    print("""
Manual Download Instructions:

Option 1 - Browser Download (Recommended):
-------------------------------------------
Open this URL in your browser:

https://huggingface.co/ultralytics/yolov8/resolve/main/yolov8m.pt

Save the file to: d:\\machine_learning_exp3\\yolov8m.pt

File size should be: 48-55 MB

Option 2 - Use Smaller Model (6MB):
--------------------------------------
Run: python train_yolo_nano.py

This uses YOLOv8n (nano) which is much smaller.

Option 3 - Use VPN/Proxy:
------------------------
If you have VPN or proxy, enable it and run this script again.

For detailed help, read: 模型下载问题解决方案.md
""")


if __name__ == '__main__':
    main()
