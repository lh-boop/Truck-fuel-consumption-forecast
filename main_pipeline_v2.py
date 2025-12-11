# main_pipeline_v2.py
from enhanced_clean_v2 import EnhancedDataProcessorV2
from new_model import prepare_xy, evaluate_ensemble, predict_ensemble
import pandas as pd
import os

def run_pipeline_optimized(train_path="public_train.csv", test_path="public_test.csv", out_submission="final_submission.csv"):
    print("="*60)
    print("🚀 启动终极稳健版：物理画像 + 双模型")
    print("="*60)
    
    # 1. Clean
    proc = EnhancedDataProcessorV2()
    # ⚠️ 确保顺序：先 load，后 create_features
    proc.load_data(train_path, test_path) \
        .remove_duplicates() \
        .drop_high_missing() \
        .smart_impute_numeric() \
        .robust_outlier_handling() \
        .create_features() \
        .detect_and_encode_categoricals() \
        .select_features(top_k=70) \
        .scale()
        
    train_clean, test_clean, _ = proc.get_processed()
    
    # 2. Prepare
    data_res = prepare_xy(train_clean, target_col='fuel_consumption_sum')
    X, y = data_res[0], data_res[1]
    
    # 3. Train
    results = evaluate_ensemble(X, y, n_splits=5) 
    
    # 4. Predict
    if test_clean is not None:
        X_test = test_clean[X.columns]
        for c in X.select_dtypes(include=['category']).columns:
            X_test[c] = X_test[c].astype('category')
            
        final_pred = predict_ensemble(results, X_test)
        
        # Save
        sub = pd.DataFrame({'ID': test_clean['ID'], 'fuel_consumption_sum': final_pred})
        sub.to_csv(out_submission, index=False)
        print(f"✅ Saved to {out_submission}")
        print(f"🏆 Base CV MAE: {results['score']:.4f}")

if __name__ == "__main__":
    run_pipeline_optimized(
        train_path="public_train.csv",
        test_path="public_test.csv",
        out_submission="D:\\python_study\\prediction\\result\\final_submission8.csv"
    )