# enhanced_clean_v2.py
"""
增强版数据清洗与特征工程模块 - 静态画像版 (Static Profiling)
核心策略：
1. ❌ 移除所有时间序列/插值操作 (防止乱序噪音)
2. ❌ 移除 Target Encoding (防止标签泄漏)
3. ✅ 新增设备静态画像 (Device Profiling): 让模型认识车的"性格"
4. ✅ 强化物理交互特征
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans 
import warnings
warnings.filterwarnings('ignore')

class DataConfig:
    MISSING_RATE_THRESHOLD = 0.75 
    LOW_CARDINALITY_THRESHOLD = 20
    WINSORIZE_QUANTILES = (0.001, 0.999) 
    VERBOSE = True

class EnhancedDataProcessorV2:
    def __init__(self, config=DataConfig()):
        self.config = config
        self.metadata = {}
        self.train = None
        self.test = None
        self.scaler = None

    def load_data(self, train_path, test_path=None):
        self.train = pd.read_csv(train_path)
        self.test = pd.read_csv(test_path) if test_path else None
        for df in [self.train, self.test]:
            if df is not None and 'ID' in df.columns:
                df['ID'] = df['ID'].astype(str)
        if self.config.VERBOSE:
            print(f"[load_data] train: {self.train.shape}, test: {None if self.test is None else self.test.shape}")
        return self

    def remove_duplicates(self):
        self.train = self.train.drop_duplicates()
        return self

    def drop_high_missing(self, threshold=None):
        if threshold is None: threshold = self.config.MISSING_RATE_THRESHOLD
        miss = self.train.isnull().mean()
        # 强制保留海拔列，哪怕缺失也要留着
        whitelist = ['env_observation_location_elevat', 'elevation', 'slope']
        drop_cols = []
        for col in miss.index:
            if miss[col] > threshold:
                if any(w in col for w in whitelist): continue
                drop_cols.append(col)
        if drop_cols:
            self.train.drop(columns=drop_cols, inplace=True, errors='ignore')
            if self.test is not None:
                self.test.drop(columns=drop_cols, inplace=True, errors='ignore')
        return self

    def smart_impute_numeric(self):
        numeric_cols = self.train.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != 'fuel_consumption_sum']
        
        for col in numeric_cols:
            if self.train[col].isnull().sum() == 0: continue
            
            # 🔥 修复：不再使用插值(interpolate)，因为数据可能乱序
            # 改用设备分组中位数，这是最安全的
            if 'deviceuniquecode' in self.train.columns:
                try:
                    group_median = self.train.groupby('deviceuniquecode')[col].transform('median')
                    self.train[col] = self.train[col].fillna(group_median)
                except: pass
            
            # 全局中位数兜底
            global_median = self.train[col].median()
            self.train[col].fillna(global_median, inplace=True)
            if self.test is not None and col in self.test.columns:
                self.test[col].fillna(global_median, inplace=True)
        return self

    def robust_outlier_handling(self):
        num_cols = self.train.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c != 'fuel_consumption_sum']
        q_low, q_high = self.config.WINSORIZE_QUANTILES
        for c in num_cols:
            if self.train[c].nunique() > 10:
                low = self.train[c].quantile(q_low)
                high = self.train[c].quantile(q_high)
                self.train[c] = self.train[c].clip(low, high)
                if self.test is not None and c in self.test.columns:
                    self.test[c] = self.test[c].clip(low, high)
        return self

    def detect_and_encode_categoricals(self, manual_cat=None, keep_binary_as_is=True):
        cat_cols = []
        exclude_cols = ['ID', 'deviceuniquecode', 'fuel_consumption_sum']
        for col in self.train.columns:
            if col in exclude_cols: continue
            if self.train[col].dtype == 'object' or self.train[col].dtype.name == 'category' or self.train[col].nunique(dropna=True) <= self.config.LOW_CARDINALITY_THRESHOLD:
                cat_cols.append(col)
                
        for c in cat_cols:
            self.train[c] = self.train[c].astype(str).replace('nan', 'missing')
            if self.test is not None and c in self.test.columns:
                self.test[c] = self.test[c].astype(str).replace('nan', 'missing')
            
            vals = list(self.train[c].unique())
            mapping = {v: i for i, v in enumerate(vals)}
            self.train[c] = self.train[c].map(mapping).fillna(-1).astype(int).astype('category')
            if self.test is not None and c in self.test.columns:
                self.test[c] = self.test[c].map(mapping).fillna(-1).astype(int).astype('category')
        return self

    def create_features(self):
        # 1. 物理特征 (最稳健)
        if 'speed_mean' in self.train.columns:
            self.train['speed_sq'] = self.train['speed_mean'] ** 2
            self.train['speed_cu'] = self.train['speed_mean'] ** 3
            if self.test is not None:
                self.test['speed_sq'] = self.test['speed_mean'] ** 2
                self.test['speed_cu'] = self.test['speed_mean'] ** 3

        if all(c in self.train.columns for c in ['speed_mean', 'engine_percent_load_at_current_speed_mean']):
            speed = self.train['speed_mean']
            load = self.train['engine_percent_load_at_current_speed_mean']
            # 功率代理：P ~ v^3 * load
            self.train['power_proxy'] = self.train['speed_cu'] * load
            # 动量代理：P ~ v * load
            self.train['momentum_proxy'] = speed * load
            # 效率比率
            self.train['efficiency_ratio'] = speed / (load + 1)
            
            if self.test is not None:
                speed_t = self.test['speed_mean']
                load_t = self.test['engine_percent_load_at_current_speed_mean']
                self.test['power_proxy'] = self.test['speed_cu'] * load_t
                self.test['momentum_proxy'] = speed_t * load_t
                self.test['efficiency_ratio'] = speed_t / (load_t + 1)

        # 2. 设备静态画像 (Device Profiling) - 🔥 核心替代方案
        # 我们不统计油耗，而是统计这辆车的"平均负载"和"平均速度"
        # 这能告诉模型：这是一辆重车，还是一辆快车
        if 'deviceuniquecode' in self.train.columns:
            if self.config.VERBOSE: print("⚙️ Generating Device Profiles (Static Stats)...")
            
            profile_cols = ['speed_mean', 'engine_percent_load_at_current_speed_mean']
            if 'rpm_mean' in self.train.columns: profile_cols.append('rpm_mean')
            
            # 在全量数据(如果可能)或训练集上计算画像
            # 这里为了安全，我们分别计算，测试集使用自己的统计信息（或映射训练集，这里选择映射更安全）
            
            # 计算训练集的画像 map
            profile_maps = {}
            for col in profile_cols:
                # 计算每辆车的均值和标准差
                stats = self.train.groupby('deviceuniquecode')[col].agg(['mean', 'std'])
                stats.columns = [f'profile_{col}_mean', f'profile_{col}_std']
                self.train = self.train.merge(stats, on='deviceuniquecode', how='left')
                
                if self.test is not None and 'deviceuniquecode' in self.test.columns:
                    self.test = self.test.merge(stats, on='deviceuniquecode', how='left')
                    # 填充新车的画像为全局均值
                    for new_col in stats.columns:
                        global_mean = self.train[new_col].mean()
                        self.test[new_col] = self.test[new_col].fillna(global_mean)

        # 3. K-Means 聚类 (基于物理属性)
        if all(c in self.train.columns for c in ['speed_mean', 'engine_percent_load_at_current_speed_mean']):
            if self.config.VERBOSE: print("⚙️ Generating Driving Style Clusters...")
            cols = ['speed_mean', 'engine_percent_load_at_current_speed_mean']
            if 'rpm_mean' in self.train.columns: cols.append('rpm_mean')
            
            scaler_km = StandardScaler()
            X_cluster = self.train[cols].fillna(0)
            X_scaled = scaler_km.fit_transform(X_cluster)
            
            kmeans = KMeans(n_clusters=12, random_state=42, n_init=10)
            
            # 分步赋值
            labels_tr = kmeans.fit_predict(X_scaled)
            self.train['driving_style'] = labels_tr
            self.train['driving_style'] = self.train['driving_style'].astype('category')
            
            if self.test is not None:
                X_cluster_test = self.test[cols].fillna(0)
                X_scaled_test = scaler_km.transform(X_cluster_test)
                labels_te = kmeans.predict(X_scaled_test)
                self.test['driving_style'] = labels_te
                self.test['driving_style'] = self.test['driving_style'].astype('category')

        return self

    def select_features(self, top_k=70):
        target = 'fuel_consumption_sum'
        drop_cols = ['ID', 'deviceuniquecode', target]
        
        num_cols = self.train.select_dtypes(include=[np.number]).columns.tolist()
        candidates = [c for c in num_cols if c not in drop_cols]
        
        corr_scores = self.train[candidates].corrwith(self.train[target]).abs().sort_values(ascending=False)
        
        # 强制保留画像特征和物理特征
        force_keep = ['speed_mean', 'speed_sq', 'speed_cu', 'power_proxy', 'momentum_proxy', 
                      'engine_percent_load_at_current_speed_mean']
        # 自动保留 profile 特征
        profile_cols = [c for c in self.train.columns if 'profile_' in c]
        force_keep.extend(profile_cols)
        
        force_keep = [c for c in force_keep if c in self.train.columns]
        selected_num = list(set(corr_scores.head(top_k).index.tolist() + force_keep))
        cat_cols = self.train.select_dtypes(include=['category']).columns.tolist()
        
        final_cols = selected_num + cat_cols + [target] + [c for c in ['ID', 'deviceuniquecode'] if c in self.train.columns]
        
        self.train = self.train[final_cols]
        if self.test is not None:
            final_test_cols = [c for c in final_cols if c in self.test.columns and c != target]
            self.test = self.test[final_test_cols]
            
        if self.config.VERBOSE:
            print(f"[select_features] Selected {len(final_cols)-3} features")
        return self

    def scale(self):
        if self.test is not None:
            for c in self.train.columns:
                if c not in self.test.columns and c != 'fuel_consumption_sum': self.test[c] = 0
            self.test = self.test[self.train.drop(columns=['fuel_consumption_sum']).columns]

        exclude = ['ID', 'deviceuniquecode', 'fuel_consumption_sum']
        cat_cols = self.train.select_dtypes(include=['category']).columns.tolist()
        exclude.extend(cat_cols)
        
        feature_cols = [c for c in self.train.columns if c not in exclude]
        self.scaler = StandardScaler()
        self.train[feature_cols] = self.scaler.fit_transform(self.train[feature_cols].fillna(0))
        if self.test is not None:
            self.test[feature_cols] = self.scaler.transform(self.test[feature_cols].fillna(0))
        return self

    def get_processed(self):
        return self.train, self.test, self.metadata