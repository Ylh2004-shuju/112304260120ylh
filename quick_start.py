# -*- coding: utf-8 -*-
"""
交通标志检测 - 快速启动脚本
============================
一键运行：训练 + 验证 + 生成提交文件

使用方法：
    python quick_start.py
"""

import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def main():
    print("\n" + "="*70)
    print("  🚦 YOLOv8 交通标志检测 - 快速启动")
    print("="*70)
    print("  作者: 杨淋皓 | 学号: 112304260120")
    print("="*70)

    # 导入主程序
    from yolov8_traffic_sign_detection import (
        check_dependencies,
        train_model,
        generate_submission,
        validate_model
    )

    # 路径配置
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / "第4次实验数据及提交格式 (1)"
    DATA_YAML = DATA_DIR / "data.yaml"
    TEST_DIR = DATA_DIR / "test" / "images"
    OUTPUT_CSV = PROJECT_ROOT / "results" / "submission_yolov8.csv"

    # 确保输出目录存在
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: 检查依赖
    print("\n📦 [1/4] 检查环境...")
    check_dependencies()

    # Step 2: 训练模型
    print("\n🚀 [2/4] 训练YOLOv8模型...")
    model_path = train_model(
        data_yaml_path=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=16,
        model_size='m'
    )

    # Step 3: 验证模型
    print("\n📊 [3/4] 验证模型性能...")
    validate_model(model_path, str(DATA_YAML))

    # Step 4: 生成提交文件
    print("\n🔍 [4/4] 生成提交文件...")
    generate_submission(
        model_path=model_path,
        test_dir=str(TEST_DIR),
        output_csv=str(OUTPUT_CSV),
        conf_threshold=0.001
    )

    print("\n" + "="*70)
    print("  🎉 全部完成！")
    print(f"  📁 提交文件位置: {OUTPUT_CSV}")
    print(f"  🤖 模型位置: {model_path}")
    print("="*70)
    print("\n💡 提示:")
    print("   - 可以将 submission_yolov8.csv 提交到Kaggle")
    print("   - 训练结果保存在 runs/detect/traffic_sign_detect/")
    print("   - 如需调整参数，请编辑 yolov8_traffic_sign_detection.py")
    print()


if __name__ == '__main__':
    main()
