# new_model.py - 稳健双模型版
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor 
from sklearn.base import clone

def prepare_xy(train_clean, target_col='fuel_consumption_sum', id_col='ID', device_col='deviceuniquecode'):
    exclude = [target_col, id_col, device_col]
    cols = [c for c in train_clean.columns if c not in exclude]
    return train_clean[cols], train_clean[target_col], None

def evaluate_ensemble(X, y, groups=None, n_splits=5, random_state=42):
    print(f"🚀 双模型稳健评估 (LGBM + XGB)...")
    
    # LGBM
    lgbm = LGBMRegressor(
        objective='mae', n_estimators=4000, learning_rate=0.02,
        num_leaves=100, max_depth=9, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=2.0, reg_lambda=2.0, random_state=random_state, n_jobs=-1, verbose=-1
    )

    # XGB
    xgb = XGBRegressor(
        objective='reg:absoluteerror', n_estimators=3000, learning_rate=0.015,
        max_depth=7, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=5.0, reg_lambda=5.0, random_state=random_state, n_jobs=-1,
        enable_categorical=True
    )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    oof_l = np.zeros(len(y))
    oof_x = np.zeros(len(y))
    models_l, models_x = [], []
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        
        ml = clone(lgbm).fit(X_tr, y_tr)
        oof_l[val_idx] = np.maximum(ml.predict(X_val), 0)
        models_l.append(ml)
        
        mx = clone(xgb).fit(X_tr, y_tr)
        oof_x[val_idx] = np.maximum(mx.predict(X_val), 0)
        models_x.append(mx)
        
        sl = mean_absolute_error(y_val, oof_l[val_idx])
        sx = mean_absolute_error(y_val, oof_x[val_idx])
        print(f"Fold {fold+1}: LGBM={sl:.4f}, XGB={sx:.4f}")

    best_w, best_score = 0.5, float('inf')
    for w in np.arange(0, 1.01, 0.05):
        s = mean_absolute_error(y, w*oof_l + (1-w)*oof_x)
        if s < best_score: best_score, best_w = s, w
        
    print(f"🏆 Best W: {best_w:.2f} (MAE: {best_score:.4f})")
    
    return {'lgbm': models_l, 'xgb': models_x, 'w': best_w, 'score': best_score}

def predict_ensemble(res, X_test):
    pl = np.mean([m.predict(X_test) for m in res['lgbm']], axis=0)
    px = np.mean([m.predict(X_test) for m in res['xgb']], axis=0)
    final = res['w'] * pl + (1-res['w']) * px
    return np.maximum(final, 0)