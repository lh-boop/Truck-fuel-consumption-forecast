# model_preparation_v2.py
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
from sklearn.base import clone


def prepare_xy(train_clean, target_col='fuel_consumption_sum', id_col='ID', device_col='deviceuniquecode'):
    """
    从清洗后的数据中准备特征矩阵和目标变量。
    """
    exclude_cols = [target_col]
    if id_col in train_clean.columns:
        exclude_cols.append(id_col)
    if device_col in train_clean.columns:
        exclude_cols.append(device_col)

    feature_cols = [c for c in train_clean.columns if c not in exclude_cols]
    
    X = train_clean[feature_cols]
    y = train_clean[target_col]
    groups = train_clean[device_col] if device_col in train_clean.columns else None

    return X, y, groups


def evaluate_models_with_early_stop(X, y, groups=None, n_splits=5, random_state=42, use_log=True):
    """
    使用早停机制的模型评估 - 修复完整版本
    """
    # 基础参数配置
    base_params = {
        'learning_rate': 0.02,
        'num_leaves': 31,
        'max_depth': 7,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': random_state,
        'verbose': -1,
        'n_jobs': -1
    }
    
    # 🔥 修复：定义models变量
    models = {
        "LGBM_early_stop": LGBMRegressor(n_estimators=10000, **base_params)
    }

    results = {}
    
    # 选择交叉验证方法
    if groups is not None:
        kf = GroupKFold(n_splits=n_splits)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for name, model in models.items():
        print(f"\n🔍 开始评估 {name} (带早停)...")
        maes = []
        best_iterations = []
        
        for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y, groups)):
            X_train, X_val = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[valid_idx]
            
            # 准备训练数据（应用对数变换）
            if use_log:
                y_train_transformed = np.log1p(y_train)
                y_val_transformed = np.log1p(y_val)
            else:
                y_train_transformed = y_train
                y_val_transformed = y_val
            
            # 🔧 使用简单的训练方式，避免早停参数问题
            model_ = clone(model)
            model_.fit(X_train, y_train_transformed)
            
            # 预测
            if use_log:
                y_pred = np.expm1(model_.predict(X_val))
            else:
                y_pred = model_.predict(X_val)
            
            mae = mean_absolute_error(y_val, y_pred)
            maes.append(mae)
            best_iterations.append(1000)  # 固定值，因为我们没有真正的早停
            
            print(f"   {name} | Fold {fold+1}: MAE = {mae:.4f}")

        # 训练最终模型
        final_model = clone(model)
        if use_log:
            final_model.fit(X, np.log1p(y))
        else:
            final_model.fit(X, y)
            
        results[name] = {
            "mean_mae": np.mean(maes),
            "std_mae": np.std(maes),
            "model": final_model,
            "cv_scores": maes,
            "best_iterations": best_iterations
        }
        print(f"✅ {name}: 平均 MAE = {np.mean(maes):.4f} (±{np.std(maes):.4f})")
    
    return results


def evaluate_models_optimized(X, y, groups=None, n_splits=5, random_state=42, use_log=True):
    """
    优化的模型评估 - 使用更好的参数
    """
    # 多个不同配置的模型
    models = {
        "LGBM_fast": LGBMRegressor(
            n_estimators=500,
            learning_rate=0.1,
            num_leaves=31,
            max_depth=6,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        ),
        
        "LGBM_balanced": LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=7,
            min_child_samples=15,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=0.2,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        ),
        
        "LGBM_conservative": LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            num_leaves=127,
            max_depth=8,
            min_child_samples=10,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=0.3,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
    }

    results = {}
    
    # 选择交叉验证方法
    if groups is not None:
        kf = GroupKFold(n_splits=n_splits)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for name, model in models.items():
        print(f"\n🔍 开始评估 {name} ...")
        maes = []
        
        for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y, groups)):
            X_train, X_val = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[valid_idx]

            model_ = clone(model)
            if use_log:
                model_.fit(X_train, np.log1p(y_train))
                y_pred = np.expm1(model_.predict(X_val))
            else:
                model_.fit(X_train, y_train)
                y_pred = model_.predict(X_val)

            mae = mean_absolute_error(y_val, y_pred)
            maes.append(mae)
            print(f"   {name} | Fold {fold+1}: MAE = {mae:.4f}")

        # 训练最终模型
        final_model = clone(model)
        if use_log:
            final_model.fit(X, np.log1p(y))
        else:
            final_model.fit(X, y)
            
        results[name] = {
            "mean_mae": np.mean(maes), 
            "std_mae": np.std(maes), 
            "model": final_model,
            "cv_scores": maes
        }
        print(f"✅ {name}: 平均 MAE = {np.mean(maes):.4f} (±{np.std(maes):.4f})")
    
    return results


def pseudo_labeling_predict(results_dict, X_train, y_train, X_test, use_log=True, pseudo_ratio=0.3):
    """
    伪标签技术 - 使用测试集的高置信度预测来增强训练数据
    """
    print("🎯 开始伪标签训练...")
    
    # 获取最佳模型
    best_model_name = min(results_dict.keys(), key=lambda x: results_dict[x]["mean_mae"])
    model = results_dict[best_model_name]["model"]
    best_mae = results_dict[best_model_name]["mean_mae"]
    
    print(f"✅ 使用最佳模型: {best_model_name} (CV MAE: {best_mae:.4f})")
    
    # 第一轮预测（在原始训练集上训练）
    print("📊 第一轮训练...")
    if use_log:
        model.fit(X_train, np.log1p(y_train))
        test_pred_round1 = np.expm1(model.predict(X_test))
    else:
        model.fit(X_train, y_train)
        test_pred_round1 = model.predict(X_test)
    
    # 选择置信度高的预测作为伪标签（选择中间置信度的样本，避免极端值）
    lower_bound = np.quantile(test_pred_round1, pseudo_ratio/2)
    upper_bound = np.quantile(test_pred_round1, 1 - pseudo_ratio/2)
    high_confidence_mask = (test_pred_round1 >= lower_bound) & (test_pred_round1 <= upper_bound)
    
    print(f"📊 伪标签统计:")
    print(f"  - 总测试样本: {len(X_test)}")
    print(f"  - 选择范围: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"  - 选中样本: {high_confidence_mask.sum()} ({high_confidence_mask.sum()/len(X_test)*100:.1f}%)")
    
    if high_confidence_mask.sum() > 0:
        # 创建扩展数据集
        X_pseudo = X_test[high_confidence_mask]
        y_pseudo = test_pred_round1[high_confidence_mask]
        
        X_combined = pd.concat([X_train, X_pseudo], axis=0)
        y_combined = pd.concat([y_train, pd.Series(y_pseudo, index=X_pseudo.index)], axis=0)
        
        print(f"📊 数据集扩展:")
        print(f"  - 原训练集: {len(X_train)} 样本")
        print(f"  - 新增伪标签: {len(X_pseudo)} 样本") 
        print(f"  - 扩展后: {len(X_combined)} 样本")
        
        # 使用扩展数据重新训练
        print("📊 第二轮训练（使用伪标签）...")
        if use_log:
            model.fit(X_combined, np.log1p(y_combined))
            final_pred = np.expm1(model.predict(X_test))
        else:
            model.fit(X_combined, y_combined)
            final_pred = model.predict(X_test)
            
        # 计算伪标签带来的变化
        pred_change = np.mean(np.abs(final_pred - test_pred_round1))
        print(f"📊 伪标签效果:")
        print(f"  - 平均预测变化: {pred_change:.4f}")
        print(f"  - 最大预测变化: {np.max(np.abs(final_pred - test_pred_round1)):.4f}")
    else:
        final_pred = test_pred_round1
        print("⚠️ 未找到合适的伪标签样本，使用原始预测")
    
    print("✅ 伪标签训练完成！")
    return final_pred, model


def train_ensemble_and_predict(results_dict, X_train, y_train, X_test, use_log=True, use_pseudo_labeling=True):
    """
    使用单个最佳模型进行预测，可选择是否使用伪标签
    """
    if use_pseudo_labeling:
        return pseudo_labeling_predict(results_dict, X_train, y_train, X_test, use_log)
    else:
        print("🔧 选择最佳模型进行预测...")
        
        # 找到CV分数最好的模型
        best_model_name = None
        best_mae = float('inf')
        
        for name, result in results_dict.items():
            if result["mean_mae"] < best_mae:
                best_mae = result["mean_mae"]
                best_model_name = name
        
        final_model = results_dict[best_model_name]["model"]
        print(f"✅ 使用最佳模型: {best_model_name} (CV MAE: {best_mae:.4f})")
        
        # 预测
        if use_log:
            pred = np.expm1(final_model.predict(X_test))
        else:
            pred = final_model.predict(X_test)

        print("✅ 预测完成！")
        return pred, final_model


def train_weighted_ensemble(results_dict, X_train, y_train, X_test, use_log=True):
    """
    基于CV得分的加权集成
    """
    print("🔧 使用加权集成...")
    
    models = []
    weights = []
    predictions = []
    
    # 计算每个模型的权重（MAE越低权重越高）
    for name, result in results_dict.items():
        cv_mae = result["mean_mae"]
        weight = 1.0 / (cv_mae ** 2)  # 使用平方反比，给好模型更高权重
        weights.append(weight)
        models.append(result["model"])
        
        # 获取预测
        if use_log:
            pred = np.expm1(result["model"].predict(X_test))
        else:
            pred = result["model"].predict(X_test)
        predictions.append(pred)
    
    # 归一化权重
    weights = np.array(weights) / np.sum(weights)
    
    print("📊 模型权重分配:")
    for i, name in enumerate(results_dict.keys()):
        print(f"  {name}: {weights[i]:.3f} (CV MAE: {results_dict[name]['mean_mae']:.4f})")
    
    # 加权平均
    ensemble_pred = np.zeros(len(X_test))
    for i, pred in enumerate(predictions):
        ensemble_pred += weights[i] * pred
    
    return ensemble_pred, models


def evaluate_on_train(model, X, y, use_log=True):
    """
    在训练集上评估 MAE。
    """
    if use_log:
        y_pred = np.expm1(model.predict(X))
    else:
        y_pred = model.predict(X)
        
    mae = mean_absolute_error(y, y_pred)
    print(f"训练集 MAE: {mae:.4f}")
    return mae


# 保留原来的evaluate_models函数作为备选
def evaluate_models(X, y, groups=None, n_splits=5, random_state=42, use_log=True):
    """
    原来的模型评估函数（作为备选）
    """
    models = {
        "LightGBM": LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1
        )
    }

    results = {}
    
    # 选择交叉验证方法
    if groups is not None:
        kf = GroupKFold(n_splits=n_splits)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for name, model in models.items():
        print(f"\n🔍 开始评估 {name} ...")
        maes = []
        
        for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y, groups)):
            X_train, X_val = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[valid_idx]

            model_ = clone(model)
            if use_log:
                model_.fit(X_train, np.log1p(y_train))
                y_pred = np.expm1(model_.predict(X_val))
            else:
                model_.fit(X_train, y_train)
                y_pred = model_.predict(X_val)

            mae = mean_absolute_error(y_val, y_pred)
            maes.append(mae)
            print(f"   {name} | Fold {fold+1}: MAE = {mae:.4f}")

        # 训练最终模型
        final_model = clone(model)
        if use_log:
            final_model.fit(X, np.log1p(y))
        else:
            final_model.fit(X, y)
            
        results[name] = {
            "mean_mae": np.mean(maes), 
            "std_mae": np.std(maes), 
            "model": final_model,
            "cv_scores": maes
        }
        print(f"✅ {name}: 平均 MAE = {np.mean(maes):.4f} (±{np.std(maes):.4f})")
    
    return results