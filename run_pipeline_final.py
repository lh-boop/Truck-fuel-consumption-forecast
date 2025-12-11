# run_pipeline_final.py
# -*- coding: utf-8 -*-
"""
全流程运行脚本 - 高性能版 (High Performance)
内存充足模式：启用全部模型 + 动态堆叠 + 最佳质量预设
"""

import subprocess
import sys
from pathlib import Path
import time
import pandas as pd

# 设置 Pandas 选项以抑制 FutureWarning，让日志更干净
pd.set_option('future.no_silent_downcasting', True)

# --- 1. 路径配置 ---
BASE_DIR = Path(r"D:\python_study\prediction")

# 原始数据
RAW_TRAIN = BASE_DIR / "public_train.csv"
RAW_TEST = BASE_DIR / "public_test.csv"

# 中间文件 (放在 data_processed)
PROCESSED_DIR = BASE_DIR / "data_processed"
CLEAN_TRAIN = PROCESSED_DIR / "train_clean_plus.csv"
CLEAN_TEST = PROCESSED_DIR / "test_clean_plus.csv"
METADATA_PATH = PROCESSED_DIR / "metadata.json"
FEATURE_LIST = PROCESSED_DIR / "features.txt"

# 最终结果输出目录
RESULT_DIR = BASE_DIR / "result"
# 最终提交文件完整路径
SUBMISSION_FILE = RESULT_DIR / "final_submission.csv"

# --- 2. 参数配置 ---
# 清洗参数
MISSING_THRESHOLD = 0.75
DOMINANT_THRESHOLD = 0.98
FEATURE_MODE = "plus"

# 模型参数
# 既然内存充足，建议给予充足的时间让 AutoGluon 搜索最佳模型
TIME_LIMIT = 3600  # 1小时 (可根据需求调整，例如 7200)

def run_command(cmd, step_name):
    print(f"\n{'='*20} Running Step: {step_name} {'='*20}")
    print(f"Command: {' '.join([str(c) for c in cmd])}")
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"❌ Error in step {step_name}! Process exited with code {result.returncode}")
        sys.exit(1)
        
    elapsed = time.time() - start_time
    print(f"✅ Step {step_name} completed in {elapsed:.2f} seconds.")

def main():
    # 确保目录结构存在 (防止 FileNotFoundError)
    if not RESULT_DIR.exists():
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if not PROCESSED_DIR.exists():
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 清洗训练集
    clean_train_cmd = [
        sys.executable, "clean.py",
        "--input", str(RAW_TRAIN),
        "--output", str(CLEAN_TRAIN),
        "--metadata", str(METADATA_PATH),
        "--feature-list", str(FEATURE_LIST),
        "--feature-mode", FEATURE_MODE,
        "--missing-rate-threshold", str(MISSING_THRESHOLD),
        "--dominant-value-threshold", str(DOMINANT_THRESHOLD)
    ]
    run_command(clean_train_cmd, "Clean Training Data")

    # 2. 清洗测试集
    clean_test_cmd = [
        sys.executable, "clean.py",
        "--input", str(RAW_TEST),
        "--output", str(CLEAN_TEST),
        "--metadata", str(METADATA_PATH),
        "--feature-mode", FEATURE_MODE,
        "--test"
    ]
    run_command(clean_test_cmd, "Clean Test Data")

    # 3. 模型训练与预测
    model_cmd = [
        sys.executable, "final_model.py",
        "--train-clean", str(CLEAN_TRAIN),
        "--test-clean", str(CLEAN_TEST),
        "--output-file", str(SUBMISSION_FILE), # 直接传入最终CSV文件的绝对路径
        "--time-limit", str(TIME_LIMIT)
    ]
    run_command(model_cmd, "AutoGluon Training & Inference")

    print(f"\n🎉 Pipeline finished successfully!")
    print(f"📄 Result saved to: {SUBMISSION_FILE}")

if __name__ == "__main__":
    main()