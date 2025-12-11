import argparse
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
from pathlib import Path
import shutil
import warnings

# 忽略 pandas 的警告，保持日志整洁
warnings.simplefilter(action='ignore', category=FutureWarning)

class AutoGluonTrainer:
    def __init__(self, train_path, test_path, output_file, time_limit=3600):
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        
        # output_file 是最终 csv 的完整路径 
        self.output_file = Path(output_file)
        
        # 临时模型目录：放在 output_file 同级目录下的 temp 文件夹中，这样不会污染 result 根目录
    
        self.model_save_path = self.output_file.parent / "ag_models_temp"
        
        self.time_limit = time_limit
        self.target_col = "fuel_consumption_sum"
        self.id_col = "ID"

    def load_data(self):
        print(f"Loading training data from {self.train_path}...")
        self.train_df = pd.read_csv(self.train_path)
        
        print(f"Loading test data from {self.test_path}...")
        self.test_df = pd.read_csv(self.test_path)
        
        # 强制 geo_bin_id 为对象类型 
        if "geo_bin_id" in self.train_df.columns:
            self.train_df["geo_bin_id"] = self.train_df["geo_bin_id"].astype("object")
        if "geo_bin_id" in self.test_df.columns:
            self.test_df["geo_bin_id"] = self.test_df["geo_bin_id"].astype("object")

    def train(self):
        print("Starting AutoGluon training (High Performance Mode)...")
        
        # 准备训练数据，剔除ID
        train_data = self.train_df.drop(columns=[self.id_col], errors='ignore')

        # 初始化 Predictor
        predictor = TabularPredictor(
            label=self.target_col,
            path=str(self.model_save_path),
            eval_metric='mean_absolute_error', 
            problem_type='regression',
            verbosity=2
        )

        # 高性能训练配置 
        predictor.fit(
            train_data,
            presets='best_quality', # 启用 K-Fold Bagging + Stacking
            time_limit=self.time_limit,
            
            # 开启 Dynamic Stacking 自动检测过拟合
            dynamic_stacking=True, 
            
            # 包含所有模型 
            excluded_model_types=[], 
            
            # 基础特征过滤
            ag_args_fit={'drop_unique': True},
        )
        
        self.predictor = predictor
        
        print("\nModel Leaderboard (Validation Scores):")
        print(predictor.leaderboard(silent=True))

    def predict_and_submit(self):
        print("\nRunning inference on test set...")
        
        # 准备测试数据
        X_test = self.test_df.drop(columns=[self.id_col], errors='ignore')
        
        # 预测 
        y_pred = self.predictor.predict(X_test)
        
        # 物理修正：燃油消耗不能为负
        y_pred = y_pred.clip(lower=0)
        
        # 组装结果
        submission = pd.DataFrame()
        if self.id_col in self.test_df.columns:
            submission[self.id_col] = self.test_df[self.id_col]
        else:
            submission[self.id_col] = self.test_df.index
            
        submission[self.target_col] = y_pred
        
        # 保存文件
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(self.output_file, index=False)
        print(f"Submission saved to: {self.output_file}")

    def cleanup(self):
        """清理临时模型文件 (释放空间)"""
        try:
            if self.model_save_path.exists():
                print(f"Cleaning up temporary models at {self.model_save_path}...")
                shutil.rmtree(self.model_save_path, ignore_errors=True)
        except Exception as e:
            print(f"Warning: Could not delete temp files: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clean", required=True)
    parser.add_argument("--test-clean", required=True)
    parser.add_argument("--output-file", required=True, help="Full path to final submission csv")
    parser.add_argument("--time-limit", type=int, default=3600)
    
    args = parser.parse_args()
    
    trainer = AutoGluonTrainer(
        train_path=args.train_clean,
        test_path=args.test_clean,
        output_file=args.output_file,
        time_limit=args.time_limit
    )
    
    trainer.load_data()
    trainer.train()
    trainer.predict_and_submit()
    trainer.cleanup()

if __name__ == "__main__":
    main()