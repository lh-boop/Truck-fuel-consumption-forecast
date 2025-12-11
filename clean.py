
"""
功能：
- 读取原始数据（支持训练集 public_train.csv 和测试集 public_test.csv）
- 高级数据清洗：
  * 缺失率阈值删除高缺失列
  * 物理边界裁剪（带裁剪指示列）
  * 哨兵值处理（温度、降水、风速等）
  * 分位数温莎化（使用训练集边界）
  * 近常量列删除（低方差列）
  * 低基数整型转类别列
- 特征工程（plus模式）：
  * 燃油效率指标（fuel_per_duration, fuel_per_distance）
  * 行为比率（idle_ratio, cruise_ratio, brake_ratio）
  * 速度分段占比（低/中/高三档）
  * 时间周期特征（sin/cos, 高峰时段指示）
  * 交互特征（雨天×高速, 逆风×高速, 低温×起步）
- 元数据管理：
  * 训练集：计算并保存所有预处理参数
  * 测试集：严格加载并应用训练集参数
- 导出清洗后的CSV：
  * 训练集：最后一列为 fuel_consumption_sum（目标）
  * 测试集：仅包含特征列，无目标列

"""

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


# 辅助函数 - 保持原逻辑不变
def _winsorize_by_quantile(series: pd.Series, precomputed_bounds=None, q_low=0.005, q_high=0.995):
    """
    用分位数裁剪（温莎化）抑制极端值；仅对数值列生效。
    """
    if not pd.api.types.is_numeric_dtype(series):
        return series

    if precomputed_bounds is not None:
        low, high = precomputed_bounds
    else:
        # 使用非nan值计算分位数，避免nan值影响边界
        valid_series = series.dropna()
        low, high = valid_series.quantile([q_low, q_high])

    # 如果边界无效（例如，所有值相同），则不进行裁剪
    if low >= high:
        return series

    return series.clip(lower=low, upper=high)


def _oof_target_encode(df: pd.DataFrame, col: str, target_col: str, n_splits: int = 5, alpha: float = 20.0, random_state: int = 42):
    """
    针对高基数类别做K折OOF目标均值编码（带平滑）。
    返回：(oof_encoded_series_values, final_mapping_dict(str->float), global_prior)
    """
    # 仅在训练集使用OOF生成；调用方需确保 target_col 存在
    rng = np.random.RandomState(random_state)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    folds = np.array_split(idx, n_splits)

    prior = float(df[target_col].mean())
    oof = pd.Series(np.nan, index=df.index, dtype=float)

    for i in range(n_splits):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        tr = df.iloc[tr_idx]
        # 使用 dropna=False 以确保包含缺失值的类别
        stats = tr.groupby(col, dropna=False)[target_col].agg(['sum', 'count'])
        stats['te'] = (stats['sum'] + alpha * prior) / (stats['count'] + alpha)
        mapping = stats['te']
        oof.iloc[val_idx] = df.iloc[val_idx][col].map(mapping)

    oof = oof.fillna(prior)

    # 最终映射（用于测试集）
    full = df.groupby(col, dropna=False)[target_col].agg(['sum', 'count'])
    full['te'] = (full['sum'] + alpha * prior) / (full['count'] + alpha)
    # 确保key为字符串，值是float，以便JSON序列化
    final_mapping = {str(k): float(v) for k, v in full['te'].to_dict().items()}

    return oof.values, final_mapping, prior


def _save_metadata(metadata: dict, metadata_path: str):
    """保存元数据到JSON文件"""
    Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, 'w', encoding='utf-8') as f:
        # default=str 用于处理像 numpy.int64 这样的不可序列化类型
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
    print(f"元数据已保存到: {metadata_path}")


def _load_metadata(metadata_path: str) -> dict:
    """从JSON文件加载元数据"""
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _clip_with_indicator(s: pd.Series, lower=None, upper=None, suffix="_clipped_ind"):
    """
    带指示列的裁剪函数。
    返回：(clipped_series, indicator_series, indicator_name)
    """
    original = s.copy()
    if lower is not None and upper is not None:
        clipped = s.clip(lower=lower, upper=upper)
    elif lower is not None:
        clipped = s.clip(lower=lower)
    elif upper is not None:
        clipped = s.clip(upper=upper)
    else:
        return s, None, None

    ind_name = f"{s.name}{suffix}"
    # 裁剪指示：新值与原值不相等 (忽略 NaN)
    ind = (clipped != original).astype("int8")
    return clipped, ind, ind_name


def _create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """创建时间的周期特征和指示特征"""
    result = df.copy()

    # Hour特征
    if "Hour" in result.columns:
        hour = result["Hour"]
        result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        # 高峰时段指示 (7-9点, 17-19点)
        result["is_peak_hour"] = (((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19))).astype("int8")
        result["is_night"] = ((hour <= 5) | (hour >= 22)).astype("int8")

    # Minute特征
    if "Minute" in result.columns:
        minute = result["Minute"]
        result["minute_sin"] = np.sin(2 * np.pi * minute / 60)
        result["minute_cos"] = np.cos(2 * np.pi * minute / 60)

    return result


class DataCleaner:
    TARGET_COL = "fuel_consumption_sum"

    # 物理边界定义
    PHYSICAL_BOUNDS = {
        "env_precip_1hr_metric": (0, 500),
        "env_precip_today_metric": (0, 1000),
        "env_wind_kph": (0, 200),
        "env_wind_gust_kph": (0, 250),
        "env_relative_humidity": (0, 100),
        "env_temp_c": (-50, 60),
        "duration_sum": (0, 24 * 3600),
        "env_visibility_km": (0, 100),
        "engine_coolant_temperature_mean": (20, 120),
        "heading_diff_std": (0, 180),
    }

    # 哨兵值定义
    SENTINEL_VALUES = {
        "ambient_air_temperature_mean": [65535, 65534, 65532],
        "env_temp_c": [-1],
        "env_precip_1hr_metric": [-999],
        "env_precip_today_metric": [-999],
        "env_wind_kph": [-999],
        "env_wind_gust_kph": [-999]
    }

    # 高缺失白名单：保留并后续用指示+分组插补
    KEEP_EVEN_IF_SPARSE = ["env_observation_location_elevat"]

    def __init__(self, is_training: bool, params: dict, metadata: dict = None):
        self.is_training = is_training
        self.params = params
        self.metadata = metadata if metadata is not None else self._init_metadata()
        self.clean_report = self._init_report()
        self.numeric_cols = []
        self.cat_cols = []

    def _init_metadata(self):
        """初始化空的元数据结构（用于训练集）"""
        return {
            "quantile_bounds": {},
            "clipping_bounds": {},
            "medians": {},
            "high_missing_cols": [],
            "near_constant_cols": [],
            "low_cardinality_cols": [],
            "skipped_cols": [],
            "feature_cols": [],
            "cat_cols": [],
            "feature_mode": self.params["feature_mode"],
            "speed_segment_thresholds": None,
            "target_encoding": {}
        }

    def _init_report(self):
        """初始化清理报告"""
        return {
            "input_shape": None,
            "is_training_data": self.is_training,
            "feature_mode": self.params["feature_mode"],
            "parameters": self.params,
            "removed_duplicates": 0,
            "high_missing_cols": [],
            "near_constant_cols": [],
            "low_cardinality_cols": [],
            "skipped_cols": [],
            "column_details": {}
        }

    def _drop_and_deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """删除 ID/Trip 列并处理重复行"""
        if self.is_training:
            id_like = [c for c in ["ID", "Trip_ID_first", "Trip_ID_last"] if c in df.columns]
            work_df = df.drop(columns=id_like, errors="ignore")
            print("训练集：删除ID/Trip列")
        else:
            trip_cols = [c for c in ["Trip_ID_first", "Trip_ID_last"] if c in df.columns]
            work_df = df.drop(columns=trip_cols, errors="ignore")
            print("测试集：保留ID列，删除Trip相关列")

        # 去重（仅训练集）
        if self.is_training:
            original_rows = len(work_df)
            work_df = work_df.drop_duplicates()
            self.clean_report["removed_duplicates"] = original_rows - len(work_df)
            if self.clean_report["removed_duplicates"] > 0:
                print(f"删除了 {self.clean_report['removed_duplicates']} 个重复行")
        else:
            self.clean_report["removed_duplicates"] = 0
            print("测试集保留重复数据，确保与输入顺序一致")
        
        return work_df

    def _identify_and_clean_high_missing_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        """识别和删除高缺失率列"""
        high_missing_cols = []
        if self.is_training:
            missing_rates = df.isna().mean()
            high_missing_cols_all = missing_rates[missing_rates > self.params["missing_rate_threshold"]].index.tolist()
            high_missing_cols = [c for c in high_missing_cols_all if c not in self.KEEP_EVEN_IF_SPARSE]
            
            # 更新报告和元数据
            self.metadata["high_missing_cols"] = high_missing_cols
            self.clean_report["high_missing_cols"] = [(col, float(missing_rates[col])) for col in high_missing_cols]
            if len(high_missing_cols) > 0:
                print(f"删除了 {len(high_missing_cols)} 个高缺失率列 (> {self.params['missing_rate_threshold']*100}%): {high_missing_cols}")
            if any(c in high_missing_cols_all for c in self.KEEP_EVEN_IF_SPARSE):
                print(f"保留高缺失列（白名单）：{[c for c in self.KEEP_EVEN_IF_SPARSE if c in high_missing_cols_all]}")
        else:
            # 测试集直接使用元数据
            high_missing_cols = self.metadata.get("high_missing_cols", [])

        # 删除列
        df = df.drop(columns=high_missing_cols, errors="ignore")
        self.numeric_cols = [c for c in self.numeric_cols if c not in high_missing_cols]
        self.cat_cols = [c for c in self.cat_cols if c not in high_missing_cols]

        return df

    def _identify_and_clean_near_constant_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        """识别和删除近常量列（主值占比过高）"""
        near_constant_cols = []
        skipped_cols = []
        
        if self.is_training:
            # 检查数值列
            for col in self.numeric_cols:
                if col not in df.columns: continue
                non_missing_count = df[col].notna().sum()
                if non_missing_count < self.params["min_non_missing_samples"]:
                    skipped_cols.append((col, f"样本不足: {non_missing_count} < {self.params['min_non_missing_samples']}"))
                    continue
                
                value_counts = df[col].value_counts(dropna=True)
                if len(value_counts) > 0:
                    dominant_value_ratio = value_counts.iloc[0] / non_missing_count
                    if dominant_value_ratio >= self.params["dominant_value_threshold"]:
                        near_constant_cols.append((col, dominant_value_ratio, float(value_counts.iloc[0])))

            # 检查类别列
            for col in self.cat_cols:
                if col not in df.columns: continue
                non_missing_count = df[col].notna().sum()
                if non_missing_count < self.params["min_non_missing_samples"]:
                    skipped_cols.append((col, f"样本不足: {non_missing_count} < {self.params['min_non_missing_samples']}"))
                    continue

                value_counts = df[col].value_counts(dropna=True)
                if len(value_counts) > 0:
                    dominant_value_ratio = value_counts.iloc[0] / non_missing_count
                    if dominant_value_ratio >= self.params["dominant_value_threshold"]:
                        near_constant_cols.append((col, dominant_value_ratio, float(value_counts.iloc[0])))
            
            # 更新元数据和报告
            self.metadata["near_constant_cols"] = near_constant_cols
            self.metadata["skipped_cols"] = skipped_cols
            self.clean_report["near_constant_cols"] = near_constant_cols
            self.clean_report["skipped_cols"] = skipped_cols
            print(f"删除了 {len(near_constant_cols)} 个主值占比≥{self.params['dominant_value_threshold']*100}%的列: {[col for col, _, _ in near_constant_cols]}")
            if skipped_cols:
                 print(f"跳过了 {len(skipped_cols)} 个无效列: {[col for col, _ in skipped_cols]}")

        else:
            # 测试集直接使用元数据
            near_constant_cols = self.metadata.get("near_constant_cols", [])
            skipped_cols = self.metadata.get("skipped_cols", [])

        # 删除列
        cols_to_drop = [col for col, _, _ in near_constant_cols] + [col for col, _ in skipped_cols]
        df = df.drop(columns=cols_to_drop, errors="ignore")
        self.numeric_cols = [c for c in self.numeric_cols if c not in cols_to_drop]
        self.cat_cols = [c for c in self.cat_cols if c not in cols_to_drop]
        
        return df

    def _process_sentinel_and_outlier_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理哨兵值和明显的范围异常，并生成缺失指示列"""
        missing_indicators = {}
        work_df = df.copy()

        # 1. 明确的哨兵值替换
        for col, sentinel_vals in self.SENTINEL_VALUES.items():
            if col not in work_df.columns: continue
            mask = work_df[col].isin(sentinel_vals)
            if mask.any():
                # 记录所有导致缺失的掩码
                missing_indicators[f"{col}_missing_ind"] = mask | work_df[col].isna()
                work_df[col] = work_df[col].mask(mask, np.nan)

        # 2. 隐式范围检查 (湿度/角度)
        range_check_cols = {
            "env_relative_humidity": (0, 100),
            "env_wind_degrees": (0, 360),
            "env_wind_degrees_based_on_vehicle_direction": (0, 360)
        }
        for col, (lower, upper) in range_check_cols.items():
            if col not in work_df.columns: continue
            # 修复：使用显式比较以正确包含边界值
            mask = (work_df[col] < lower) | (work_df[col] > upper)
            if mask.any():
                key = f"{col}_missing_ind"
                current_mask = missing_indicators.get(key, work_df[col].isna())
                missing_indicators[key] = (current_mask | mask)
                work_df[col] = work_df[col].mask(mask, np.nan)

        # 3. 额外的范围异常：ambient_air_temperature_mean > 100 视为无效
        if "ambient_air_temperature_mean" in work_df.columns:
            extra_mask = work_df["ambient_air_temperature_mean"] > 100
            if extra_mask.any():
                key = "ambient_air_temperature_mean_missing_ind"
                current_mask = missing_indicators.get(key, work_df["ambient_air_temperature_mean"].isna())
                missing_indicators[key] = (current_mask | extra_mask)
                work_df["ambient_air_temperature_mean"] = work_df["ambient_air_temperature_mean"].mask(extra_mask, np.nan)

        # 4. 原始缺失值指示
        for col in self.numeric_cols + self.cat_cols:
            if col in work_df.columns and work_df[col].isna().any():
                key = f"{col}_missing_ind"
                if key not in missing_indicators:
                    missing_indicators[key] = work_df[col].isna()

        # 添加缺失指示列到数据框
        for ind_name, mask in missing_indicators.items():
            work_df[ind_name] = mask.astype("int8")
        
        return work_df

    def _apply_physical_clipping(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用物理边界裁剪并生成指示列"""
        work_df = df.copy()
        clipping_bounds = {}
        
        for col, (lower, upper) in self.PHYSICAL_BOUNDS.items():
            if col not in work_df.columns: continue

            if self.is_training:
                non_missing_count = work_df[col].notna().sum()
                if non_missing_count < self.params["min_non_missing_samples"]:
                    self.clean_report["skipped_cols"].append((col, f"裁剪跳过-样本不足: {non_missing_count}"))
                    continue
                if lower >= upper:
                    self.clean_report["skipped_cols"].append((col, f"裁剪跳过-边界无效: {lower} >= {upper}"))
                    continue

                clipped_col, ind, ind_name = _clip_with_indicator(work_df[col], lower=lower, upper=upper)
                if ind is not None:
                    work_df[ind_name] = ind
                    work_df[col] = clipped_col
                    clipping_bounds[col] = {"lower": lower, "upper": upper}
            else:
                bounds = self.metadata.get("clipping_bounds", {}).get(col, {})
                if bounds and bounds.get("lower") < bounds.get("upper"):
                    lower = bounds.get("lower")
                    upper = bounds.get("upper")
                    
                    clipped_col, ind, ind_name = _clip_with_indicator(work_df[col], lower=lower, upper=upper)
                    if ind is not None:
                        work_df[ind_name] = ind
                        work_df[col] = clipped_col
        
        if self.is_training:
            self.metadata["clipping_bounds"] = clipping_bounds

        # 比例/百分比裁剪（不加指示列，视为数据清洁的硬性要求）
        proportion_cols = ["cruise_control_active_mean", "brake_switch_mean"]
        percentage_cols = ["engine_percent_load_at_current_speed_mean", "accelerator_pedal_position_mean"]

        for col in proportion_cols:
            if col in work_df.columns:
                work_df[col] = work_df[col].clip(0, 1)

        for col in percentage_cols:
            if col in work_df.columns:
                work_df[col] = work_df[col].clip(0, 100)
                
        return work_df

    def _apply_quantile_winsorization(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用分位数温莎化（用于速度/差异等变量）"""
        work_df = df.copy()
        winsorize_cols = [c for c in work_df.columns if re.search(r"^speed_|_speed$", c)]
        if "heading_diff_std" in work_df.columns:
            winsorize_cols.append("heading_diff_std")

        quantile_bounds = {}
        special_winsor_cols = {"speed_diff": (0.0025, 0.9975), "speed_trend": (0.0025, 0.9975)}

        if self.is_training:
            for col in winsorize_cols:
                if col not in work_df.columns: continue
                
                non_missing_count = work_df[col].notna().sum()
                if non_missing_count < self.params["min_non_missing_samples"]:
                    self.clean_report["skipped_cols"].append((col, f"温莎化跳过-样本不足: {non_missing_count}"))
                    continue
                
                if pd.api.types.is_numeric_dtype(work_df[col]):
                    ql, qh = special_winsor_cols.get(col, (0.005, 0.995))
                    
                    # 仅在非缺失值上计算分位数
                    valid_series = work_df[col].dropna()
                    if valid_series.empty: continue
                        
                    low, high = valid_series.quantile([ql, qh])
                    if low >= high:
                        self.clean_report["skipped_cols"].append((col, f"温莎化跳过-边界无效: {low} >= {high}"))
                        continue
                        
                    quantile_bounds[col] = {"low": float(low), "high": float(high)}
                    work_df[col] = _winsorize_by_quantile(work_df[col], precomputed_bounds=(low, high))
            
            self.metadata["quantile_bounds"] = quantile_bounds
        else:
            quantile_bounds = self.metadata.get("quantile_bounds", {})
            for col in winsorize_cols:
                if col in work_df.columns and col in quantile_bounds:
                    bounds = quantile_bounds[col]
                    if bounds.get("low") < bounds.get("high"):
                        original_values = work_df[col].copy()
                        work_df[col] = _winsorize_by_quantile(work_df[col],
                                                             precomputed_bounds=(bounds["low"], bounds["high"]))
                        
                        # 监控测试集的裁剪率
                        clipped_count = (work_df[col] != original_values).sum()
                        clipped_ratio = clipped_count / len(work_df[col])
                        if clipped_ratio > 0.05:
                            print(f"⚠️ 警告: {col} 在测试集中有 {clipped_ratio*100:.2f}% 的样本被温莎化裁剪，可能存在分布偏移")

        # 针对 speed_diff / speed_trend 的平滑压缩版本
        for col, k in [("speed_diff", 6.0), ("speed_trend", 6.0)]:
            if col in work_df.columns:
                work_df[f"{col}_asinh"] = np.arcsinh(work_df[col] / k)
                
        return work_df

    def _convert_low_cardinality_int_to_cat(self, df: pd.DataFrame) -> pd.DataFrame:
        """将低基数整型列转换为类别列"""
        work_df = df.copy()
        low_cardinality_cols = []
        
        if self.is_training:
            for col in self.numeric_cols[:]:
                if col not in work_df.columns: continue
                if pd.api.types.is_integer_dtype(work_df[col]):
                    unique_vals = work_df[col].nunique(dropna=True)
                    if unique_vals <= self.params["low_cardinality_threshold"] and unique_vals > 1:
                        work_df[col] = work_df[col].astype('object')
                        self.cat_cols.append(col)
                        self.numeric_cols.remove(col)
                        low_cardinality_cols.append(col)
            
            self.metadata["low_cardinality_cols"] = low_cardinality_cols
            print(f"转换了 {len(low_cardinality_cols)} 个低基数整型列为类别列: {low_cardinality_cols}")
        else:
            low_cardinality_cols = self.metadata.get("low_cardinality_cols", [])
            for col in low_cardinality_cols:
                if col in work_df.columns:
                    work_df[col] = work_df[col].astype('object')
                    if col in self.numeric_cols:
                        self.numeric_cols.remove(col)
                        self.cat_cols.append(col)
        
        return work_df

    def _impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """用中位数/Unknown插补缺失值"""
        work_df = df.copy()
        medians = {}
        
        if self.is_training:
            for col in self.numeric_cols:
                if col in work_df.columns and work_df[col].isna().any():
                    med = work_df[col].median()
                    if pd.notna(med):
                        work_df[col] = work_df[col].fillna(med)
                        medians[col] = med
            self.metadata["medians"] = medians
        else:
            medians = self.metadata.get("medians", {})
            for col in self.numeric_cols:
                if col in work_df.columns and col in medians:
                    work_df[col] = work_df[col].fillna(medians[col])

        # 类别列用 'Unknown' 填充
        for col in self.cat_cols:
            if col in work_df.columns:
                work_df[col] = work_df[col].fillna("Unknown")
                
        return work_df

    def _create_derived_features(self, df: pd.DataFrame, speed_thresholds: dict | None = None) -> pd.DataFrame:
        """创建基础派生特征（行为比率、年龄、距离代理等）"""
        result = df.copy()

        # 速度阈值
        low_thr = float(speed_thresholds.get("low", 10.0)) if speed_thresholds else 10.0
        high_thr = float(speed_thresholds.get("high", 60.0)) if speed_thresholds else 60.0

        # 行为比率 (直接使用均值作为比率代理)
        for col, new_name in [("cruise_control_active_mean", "cruise_ratio"), ("brake_switch_mean", "brake_ratio")]:
            if col in result.columns:
                result[new_name] = result[col]

        if "speed_mean" in result.columns:
            speed_mean = result["speed_mean"]
            # 速度分段占比 (将均值视作占比代理)
            result["speed_low_seg_ratio"] = (speed_mean < low_thr).astype(float)
            result["speed_mid_seg_ratio"] = ((speed_mean >= low_thr) & (speed_mean < high_thr)).astype(float)
            result["speed_high_seg_ratio"] = (speed_mean >= high_thr).astype(float)
            # idle 比例代理：将低速视作怠速近似
            result["idle_ratio"] = result["speed_low_seg_ratio"]

        # 时间特征：工作日/周末指示
        if "Weekday" in result.columns:
            result["is_weekend"] = (result["Weekday"] >= 5).astype("int8")

        # 车辆年龄
        if "vehicle_prod_year" in result.columns:
            result["vehicle_age"] = 2023 - result["vehicle_prod_year"]

        # 物理启发：距离近似
        if "speed_mean" in result.columns and "duration_sum" in result.columns:
            result["distance_proxy"] = result["speed_mean"] * result["duration_sum"]

            # 行为/效率差异特征
            if ("engine_percent_load_at_current_speed_mean" in result.columns and
                "accelerator_pedal_position_mean" in result.columns):
                result["load_throttle_gap"] = (
                    result["engine_percent_load_at_current_speed_mean"].astype(float)
                    - result["accelerator_pedal_position_mean"].astype(float)
                )

            if "speed_mean" in result.columns:
                sp = result["speed_mean"].astype(float)
                if "engine_percent_load_at_current_speed_mean" in result.columns:
                    result["load_per_speed"] = (result["engine_percent_load_at_current_speed_mean"] / (sp + 1e-6)).astype(float)
                if "accelerator_pedal_position_mean" in result.columns:
                    result["throttle_per_speed"] = (result["accelerator_pedal_position_mean"] / (sp + 1e-6)).astype(float)

            if "brake_ratio" in result.columns and "cruise_ratio" in result.columns:
                result["brake_x_cruise"] = (((result["brake_ratio"] > 0.05) & (result["cruise_ratio"] > 0.5))).astype("int8")
                
        # ⚠️ 原逻辑已禁用燃油效率指标，此处继续禁用以保持一致
        
        return result

    def _create_interaction_features(self, df: pd.DataFrame, speed_thresholds: dict | None = None) -> pd.DataFrame:
        """创建交互特征（雨天×高速、逆风×高速、低温×起步等）"""
        result = df.copy()

        # 高速阈值（优先使用训练分位阈值）
        high_thr = float(speed_thresholds.get("high", np.nan)) if speed_thresholds else np.nan
        mid_thr = float(speed_thresholds.get("low", np.nan)) if speed_thresholds else np.nan
        
        # 确定高速和低速的代理掩码
        if "speed_mean" in result.columns:
            if np.isfinite(high_thr):
                high_speed = result["speed_mean"] >= high_thr
            else:
                high_speed = result["speed_mean"] > result["speed_mean"].median()
            
            if np.isfinite(mid_thr):
                 low_speed = result["speed_mean"] < mid_thr
            else:
                 low_speed = result["speed_mean"] < result["speed_mean"].median()
        else:
            high_speed = pd.Series(False, index=result.index)
            low_speed = pd.Series(False, index=result.index)

        # 雨天×高速
        if ("env_precip_1hr_metric" in result.columns):
            rain = result["env_precip_1hr_metric"] > 0
            result["rain_high_speed"] = (rain & high_speed).astype("int8")

        # 逆风×高速
        headwind = None
        if "env_wind_degrees_based_on_vehicle_direction" in result.columns:
            deg = result["env_wind_degrees_based_on_vehicle_direction"]
            headwind = (deg >= 135) & (deg <= 225)
        elif ("env_wind_degrees" in result.columns) and ("heading_mean" in result.columns):
            rel = (result["env_wind_degrees"] - result["heading_mean"]).abs() % 360
            rel = rel.apply(lambda x: 360 - x if x > 180 else x)
            headwind = (rel >= 135) & (rel <= 225)

        if (headwind is not None) and ("env_wind_kph" in result.columns):
            result["headwind_high_speed"] = (headwind & high_speed).astype("int8")

        # 低温×起步（低速+高负荷）
        if ("env_temp_c" in result.columns and "engine_percent_load_at_current_speed_mean" in result.columns):
            low_temp = result["env_temp_c"] < 5
            high_load = result["engine_percent_load_at_current_speed_mean"] > 80
            result["cold_start_condition"] = (low_temp & low_speed & high_load).astype("int8")

        # 场景指示：雾/阵风
        if "env_visibility_km" in result.columns and "env_relative_humidity" in result.columns:
            result["foggy"] = ((result["env_visibility_km"] <= 2) & (result["env_relative_humidity"] >= 85)).astype("int8")

        if "env_wind_gust_kph" in result.columns:
            result["gusty"] = (result["env_wind_gust_kph"] >= 35).astype("int8")

        # 与速度分段/巡航交互
        for flag in ["is_night", "foggy", "gusty"]:
            if flag in result.columns:
                if "speed_mid_seg_ratio" in result.columns:
                    result[f"{flag}_x_midspd"] = ((result[flag] == 1) & (result["speed_mid_seg_ratio"] > 0)).astype("int8")
                if "cruise_ratio" in result.columns:
                    result[f"{flag}_x_cruise"] = ((result[flag] == 1) & (result["cruise_ratio"] > 0.5)).astype("int8")

        return result
    
    def _create_physics_inspired_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """物理启发组合特征"""
        result = df.copy()

        # 速度（km/h->m/s）
        if "speed_mean" in result.columns:
            v_kph = result["speed_mean"].astype(float)
            v_ms = v_kph * (1000.0/3600.0)
        else:
            return result # 速度缺失则无法计算

        # 空气密度因子
        air_density_factor = pd.Series(1.0, index=result.index)
        if "env_temp_c" in result.columns:
            temp_k = (result["env_temp_c"] + 273.15).clip(lower=200, upper=340)
            air_density_temp_factor = 273.15 / temp_k
            air_density_factor = air_density_temp_factor

        if "env_observation_location_elevat" in result.columns:
            elev = result["env_observation_location_elevat"].fillna(0)
            air_density_alt_factor = np.exp(-(elev.clip(lower=-500, upper=5000)) / 8400.0)
            air_density_factor = air_density_factor * air_density_alt_factor

        result["air_density_factor"] = air_density_factor.clip(lower=0.5, upper=1.6)

        # 相对风：计算逆风分量
        headwind_comp_kph = pd.Series(0.0, index=result.index)
        if "env_wind_kph" in result.columns:
            wind_kph = result["env_wind_kph"].clip(lower=0)
            headwind_ratio = pd.Series(0.0, index=result.index)
            
            if "env_wind_degrees_based_on_vehicle_direction" in result.columns:
                deg_rel = result["env_wind_degrees_based_on_vehicle_direction"].astype(float)
                # 0=顺风, 180=逆风
                ang = (np.abs(((deg_rel - 180.0) + 360.0) % 360.0 - 180.0)).clip(0, 180) 
                headwind_ratio = 1.0 - (ang / 180.0) # 1.0 for headwind, 0.0 for tailwind
            elif ("env_wind_degrees" in result.columns) and ("heading_mean" in result.columns):
                rel = (result["env_wind_degrees"].astype(float) - result["heading_mean"].astype(float)) % 360.0
                rel = rel.apply(lambda x: 360.0 - x if x > 180.0 else x)
                headwind_ratio = 1.0 - (rel / 180.0)
            
            headwind_comp_kph = (wind_kph * headwind_ratio).fillna(0)
            
        result["headwind_component_kph"] = headwind_comp_kph

        # 气动功率代理：~ rho * v^3；引入逆风后等效速度 v_eff
        v_eff_ms = ((v_kph + 0.5 * headwind_comp_kph).clip(lower=0)) * (1000.0/3600.0)
        result["drag_power_proxy"] = (result["air_density_factor"] * (v_ms ** 3)).astype(float)
        result["drag_power_headwind_proxy"] = (result["air_density_factor"] * (v_eff_ms ** 3)).astype(float)

        # 滚动阻力代理
        weight_factor = pd.Series(1.0, index=result.index)
        for w_col in ["weight_1", "weight_2"]:
            if w_col in result.columns:
                weight_factor = weight_factor + 0.01 * result[w_col].fillna(0)
        result["rolling_power_proxy"] = (weight_factor * v_ms).astype(float)
        
        # 能量版（功率 × 时长）
        if "duration_sum" in result.columns:
            dur = result["duration_sum"].astype(float).clip(lower=0)
            result["drag_energy_proxy"] = (result["drag_power_headwind_proxy"] * dur).astype(float)
            result["rolling_energy_proxy"] = (result["rolling_power_proxy"] * dur).astype(float)

        # 路况/坡度代理
        dist = result.get("distance_proxy", v_kph * result.get("duration_sum", 0)).astype(float)
        if "road_level_approximation" in result.columns:
            rla = result["road_level_approximation"].fillna(0).astype(float)
            result["grade_energy_proxy"] = (rla * dist).astype(float)
            
            pos = rla.clip(lower=0)
            neg = (-rla.clip(upper=0))
            result["grade_pos_energy"] = (pos * dist).astype(float)
            result["grade_neg_energy"] = (neg * dist).astype(float)
            denom_grade = (result["grade_pos_energy"].abs() + result["grade_neg_energy"] + 1e-6)
            result["grade_neg_ratio"] = (result["grade_neg_energy"] / denom_grade).astype(float)


        # 发动机功率代理
        if ("engine_speed_mean" in result.columns) and ("engine_percent_load_at_current_speed_mean" in result.columns):
            eng_power_proxy = (result["engine_speed_mean"].astype(float) * result["engine_percent_load_at_current_speed_mean"].astype(float))
            result["engine_power_proxy"] = eng_power_proxy
            result["power_per_speed_proxy"] = (eng_power_proxy / (v_kph + 1e-6)).astype(float)
            
            if "duration_sum" in result.columns:
                result["engine_energy_proxy"] = (eng_power_proxy * result["duration_sum"].astype(float)).astype(float)
                result["engine_energy_log1p"] = np.log1p(result["engine_energy_proxy"].clip(lower=0))
                
                # 能量占比
                result["total_energy_proxy"] = result["engine_energy_proxy"]
                for e_col, r_col in [("drag_energy_proxy", "drag_energy_ratio"), ("rolling_energy_proxy", "rolling_energy_ratio")]:
                    if e_col in result.columns:
                        result[r_col] = (result[e_col] / (result["total_energy_proxy"] + 1e-6)).astype(float)

        # 低温/高温附加损耗
        if "env_temp_c" in result.columns:
            # 冷启动/暖车 (15-温度)+ × 时长
            result["cold_excess_proxy"] = (np.maximum(0.0, 15.0 - result["env_temp_c"].astype(float)) * result.get("duration_sum", 0)).astype(float)
            # 高温空调负荷 (温度-22)+ × 时长
            result["heat_excess_proxy"] = (np.maximum(0.0, result["env_temp_c"].astype(float) - 22.0) * result.get("duration_sum", 0)).astype(float)

        # 每距离能耗代理
        if "distance_proxy" in result.columns:
            denom = (result["distance_proxy"].astype(float) + 1e-6)
            result["drag_per_distance"] = (result.get("drag_power_headwind_proxy", 0) / denom).astype(float)
            result["rolling_per_distance"] = (result.get("rolling_power_proxy", 0) / denom).astype(float)

        # HVAC负荷 × 速度/巡航 交互
        for flag in ["heat_excess_proxy", "cold_excess_proxy"]:
            if flag in result.columns and (result[flag] > 0).any():
                is_flag_active = (result[flag] > 0)
                if "speed_mid_seg_ratio" in result.columns:
                    result[f"{flag.split('_')[0]}_excess_x_midspd"] = (is_flag_active & (result["speed_mid_seg_ratio"] > 0)).astype("int8")
                if "cruise_ratio" in result.columns:
                    result[f"{flag.split('_')[0]}_excess_x_cruise"] = (is_flag_active & (result["cruise_ratio"] > 0.5)).astype("int8")

        return result
    
    def _create_plus_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """特征工程（plus模式）"""
        work_df = df.copy()
        te_mappings = {}
        te_priors = {}
        speed_thresholds = None
        
        # 1. 速度分段阈值
        if "speed_mean" in work_df.columns:
            if self.is_training:
                low_thr = float(work_df["speed_mean"].quantile(0.33))
                high_thr = float(work_df["speed_mean"].quantile(0.66))
                speed_thresholds = {"low": low_thr, "high": high_thr}
                self.metadata["speed_segment_thresholds"] = speed_thresholds
            else:
                speed_thresholds = self.metadata.get("speed_segment_thresholds", None)
        
        # 2. 地理粗网格 + 海拔按网格插补
        if ("location_9" in work_df.columns) and ("location_10" in work_df.columns):
            lon = work_df["location_9"].astype(float).clip(-180, 180)
            lat = work_df["location_10"].astype(float).clip(-90, 90)
            # 使用较粗的网格划分，保持与原逻辑一致
            lon_bin = pd.cut(lon, bins=np.arange(-180, 180.0001, 2.0), right=False)
            lat_bin = pd.cut(lat, bins=np.arange(-90, 90.0001, 2.0), right=False)
            work_df["geo_bin_id"] = (lon_bin.astype(str) + "|" + lat_bin.astype(str)).astype("object")

            if "env_observation_location_elevat" in work_df.columns:
                if self.is_training:
                    # 分组中位数
                    elev_grp_med = work_df.groupby("geo_bin_id")["env_observation_location_elevat"].median()
                    # 映射持久化
                    geo_elev_map = {str(k): (None if pd.isna(v) else float(v)) for k, v in elev_grp_med.items()}
                    te_mappings["geo_elev_median"] = geo_elev_map
                    # 填充缺失值
                    work_df["env_observation_location_elevat"] = work_df["env_observation_location_elevat"].fillna(work_df["geo_bin_id"].map(elev_grp_med))
                else:
                    elev_map = self.metadata.get("target_encoding", {}).get("geo_elev_median", {})
                    # 测试集使用训练集的映射进行插补
                    work_df["env_observation_location_elevat"] = work_df["env_observation_location_elevat"].fillna(work_df["geo_bin_id"].astype(str).map(elev_map))

        # 3. OOF目标编码
        te_cols = [c for c in ["deviceuniquecode", "driver_name_and_id", "vehicle_type", "geo_bin_id"] if c in work_df.columns]
        
        for col in te_cols:
            if self.is_training:
                if self.TARGET_COL in work_df.columns:
                    enc_vals, mapping, prior = _oof_target_encode(work_df, col, self.TARGET_COL, n_splits=5, alpha=20.0, random_state=42)
                    work_df[f"{col}_te"] = enc_vals
                    te_mappings[col] = mapping
                    te_priors[col] = float(prior)
            else:
                te_meta = self.metadata.get("target_encoding", {})
                if col in te_meta:
                    prior = float(te_meta[col].get("prior", 0.0)) if te_meta[col].get("prior") is not None else 0.0
                    mapping = te_meta[col].get("mapping", {})
                    # 将类别列转为字符串进行映射，并用全局平均值填充新类别/缺失值
                    work_df[f"{col}_te"] = work_df[col].astype(str).map(mapping).fillna(prior)

        # 4. 常规派生与交互
        work_df = self._create_derived_features(work_df, speed_thresholds=speed_thresholds)
        work_df = _create_time_features(work_df)
        work_df = self._create_interaction_features(work_df, speed_thresholds=speed_thresholds)
        work_df = self._create_physics_inspired_features(work_df)

        if self.is_training:
            # 汇总所有目标编码/映射（包括 geo_elev_median）
            self.metadata["target_encoding"] = {
                k: {"mapping": te_mappings.get(k, {}), "prior": te_priors.get(k, None)}
                for k in te_mappings.keys()
            }
            
        return work_df

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """主处理流程"""
        self.clean_report["input_shape"] = df.shape
        work_df = df.copy()

        # 1. 初始化列类型列表
        self.numeric_cols = work_df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = work_df.select_dtypes(include=["object"]).columns.tolist()
        if self.TARGET_COL in self.numeric_cols:
            self.numeric_cols.remove(self.TARGET_COL)

        # 2. 删除 ID/Trip 列和重复行
        work_df = self._drop_and_deduplicate(work_df)

        # 3. 删除高缺失率列
        work_df = self._identify_and_clean_high_missing_cols(work_df)

        # 4. 识别近常量列和样本不足的列
        work_df = self._identify_and_clean_near_constant_cols(work_df)
        
        # 5. 处理 vehicle_type one-hot 列
        veh_onehot_cols = [c for c in work_df.columns if re.fullmatch(r"vehicle_type_\d+", c)]
        if "vehicle_type" in work_df.columns and veh_onehot_cols:
            work_df = work_df.drop(columns=veh_onehot_cols)
            self.numeric_cols = [c for c in self.numeric_cols if c not in veh_onehot_cols]
            print(f"删除了 {len(veh_onehot_cols)} 个vehicle_type one-hot列（保留原始vehicle_type列）")

        # 6. 哨兵值处理、范围检查和缺失指示列生成
        work_df = self._process_sentinel_and_outlier_values(work_df)

        # 7. 物理边界裁剪（带指示列）
        work_df = self._apply_physical_clipping(work_df)

        # 8. 分位数温莎化
        work_df = self._apply_quantile_winsorization(work_df)

        # 9. 低基数整型转类别
        work_df = self._convert_low_cardinality_int_to_cat(work_df)

        # 10. 缺失值插补
        work_df = self._impute_missing_values(work_df)

        # 11. 特征工程（仅plus模式）
        if self.params["feature_mode"] == "plus":
            print("启用plus特征模式，生成派生特征...")
            work_df = self._create_plus_features(work_df)

        # 12. 最终整理列顺序
        if self.is_training:
            # 训练集：目标列放到最后
            if self.TARGET_COL in df.columns:
                work_df[self.TARGET_COL] = df[self.TARGET_COL]
                feature_cols = [c for c in work_df.columns if c != self.TARGET_COL]
                work_df = work_df[feature_cols + [self.TARGET_COL]]
            else:
                feature_cols = list(work_df.columns)
        else:
            # 测试集：ID列在前，使用训练集的特征顺序
            id_col = "ID"
            original_id = df.get(id_col, None) 

            training_feature_cols = self.metadata.get("feature_cols", [])
            # 排除 ID 列本身
            training_feature_cols = [col for col in training_feature_cols if col != id_col] 
            
            # 对齐列：确保测试集拥有训练集的所有特征列，缺失的填充 NaN
            for col in training_feature_cols:
                if col not in work_df.columns:
                    work_df[col] = np.nan

            # 按列类型正确填补缺失的对齐列
            medians = self.metadata.get("medians", {})
            cat_cols_meta = self.metadata.get("cat_cols", [])
            for col in training_feature_cols:
                if col in work_df.columns and work_df[col].isna().all():
                    if col.endswith("_missing_ind") or col.endswith("_clipped_ind"):
                        work_df[col] = 0
                    elif col in medians:
                        work_df[col] = medians[col]
                    elif col in cat_cols_meta:
                        work_df[col] = "Unknown"

            # 重新组织列：ID列在前，特征列在后
            if original_id is not None:
                # 确保 original_id 的长度与 work_df 一致，因为 work_df 可能已经去重
                work_df = work_df.loc[original_id.index] 
                work_df = pd.concat([original_id.rename(id_col), work_df[training_feature_cols]], axis=1)
                feature_cols = [id_col] + training_feature_cols
            else:
                work_df = work_df[training_feature_cols]
                feature_cols = training_feature_cols

        self.clean_report["output_shape"] = work_df.shape
        self.clean_report["feature_cols"] = feature_cols
        
        if self.is_training:
            self.metadata["feature_cols"] = feature_cols
            self.metadata["cat_cols"] = self.cat_cols # 更新最终类别列列表

        return work_df

# --- Main Logic ---

def main_pipeline(input_path: str, output_path: str, feature_list_path: str | None = None, is_test: bool = False,
                  metadata_path: str | None = None, missing_rate_threshold: float = 0.7,
                  dominant_value_threshold: float = 0.99, low_cardinality_threshold: int = 20,
                  feature_mode: str = "basic", min_non_missing_samples: int = 100):
    
    inp = Path(input_path)
    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    if feature_mode not in ["basic", "plus"]:
        raise ValueError("--feature-mode 必须是 'basic' 或 'plus'")

    # 1) 读取数据
    df = pd.read_csv(inp)
    
    # 2) 识别数据集类型
    target_col = DataCleaner.TARGET_COL
    is_training_data = target_col in df.columns
    
    if not is_test and not is_training_data:
        raise ValueError(f"找不到目标列 `{target_col}`，请确认输入文件是否为训练集，或使用 --test 参数指定为测试集。")
    if is_test and is_training_data:
        print("警告：测试集不应包含目标列，但检测到了目标列，将按训练集处理。")
        is_training_data = True
    
    # 测试集必须提供元数据文件路径
    if not is_training_data and not metadata_path:
        raise ValueError("测试集处理必须提供 --metadata 参数以加载训练集的元数据")

    # 3) 元数据处理
    metadata = None
    if not is_training_data:
        print(f"加载训练集元数据: {metadata_path}")
        metadata = _load_metadata(metadata_path)

    print(f"开始处理{'训练' if is_training_data else '测试'}数据...")
    print(f"feature_mode: {feature_mode}")

    # 4) 初始化清洗器
    params = {
        "missing_rate_threshold": missing_rate_threshold,
        "dominant_value_threshold": dominant_value_threshold,
        "low_cardinality_threshold": low_cardinality_threshold,
        "feature_mode": feature_mode,
        "min_non_missing_samples": min_non_missing_samples
    }
    cleaner = DataCleaner(is_training_data, params, metadata=metadata)
    
    # 5) 执行清洗和特征工程
    cleaned_df = cleaner.process(df)
    
    # 6) 元数据保存（仅训练集）
    if is_training_data and metadata_path:
        _save_metadata(cleaner.metadata, metadata_path)
        
    # 7) 导出
    cleaned_df.to_csv(outp, index=False)
    
    # 8) 导出详细清理报告
    report = cleaner.clean_report
    report_path = outp.with_suffix('.json').name.replace('.clean', '.clean_report')
    report_path = outp.parent / report_path
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"清理报告已保存到: {report_path}")

    # 9) 可选：导出特征列清单
    feature_cols = report["feature_cols"]
    if feature_list_path:
        Path(feature_list_path).write_text("\n".join(feature_cols), encoding="utf-8")

    # 10) 日志
    print("=== CLEANING SUMMARY ===")
    print(f"data_type:              {'Training' if is_training_data else 'Test'}")
    print(f"feature_mode:           {feature_mode}")
    print(f"input_shape:            {df.shape}")
    print(f"output_shape:           {cleaned_df.shape}")
    if is_training_data:
        print(f"target_col:             {target_col}")
    print(f"removed_duplicates:     {report['removed_duplicates']}")
    print(f"high_missing_cols:      {len(report['high_missing_cols'])}")
    print(f"near_constant_cols:     {len(report['near_constant_cols'])}")
    print(f"low_cardinality_cols:   {len(report['low_cardinality_cols'])}")
    print(f"skipped_cols:           {len(report['skipped_cols'])}")
    print(f"feature_count:          {len(feature_cols)}")
    if feature_list_path:
        print(f"feature list saved to: {feature_list_path}")
    print(f"cleaned csv saved to:   {outp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="原始数据CSV路径，如 public_train.csv 或 public_test.csv")
    parser.add_argument("--output", required=True, help="清洗后CSV输出路径，如 train_clean.csv 或 test_clean.csv")
    parser.add_argument("--feature-list", default=None, help="可选：导出特征列清单的txt路径")
    parser.add_argument("--test", action="store_true", help="指定输入文件为测试集（无目标列）")
    parser.add_argument("--metadata", default=None, help="元数据JSON文件路径：训练集时保存元数据，测试集时加载元数据")
    parser.add_argument("--missing-rate-threshold", type=float, default=0.7, help="缺失率阈值，超过此阈值的列将被删除 (默认: 0.7)")
    parser.add_argument("--dominant-value-threshold", type=float, default=0.99, help="主值占比阈值，某个取值占比≥此值的列将被删除 (默认: 0.99)")
    parser.add_argument("--low-cardinality-threshold", type=int, default=20, help="低基数整型列阈值，唯一值数量≤此值的整型列将转为类别列 (默认: 20)")
    parser.add_argument("--feature-mode", choices=["basic", "plus"], default="basic", help="特征模式：basic=仅清洗，plus=清洗+派生特征 (默认: basic)")
    parser.add_argument("--min-non-missing-samples", type=int, default=100, help="最小非缺失样本量阈值，样本不足的列将被跳过 (默认: 100，约为训练集的0.055%)")
    args = parser.parse_args()
    
    main_pipeline(
        input_path=args.input,
        output_path=args.output,
        feature_list_path=args.feature_list,
        is_test=args.test,
        metadata_path=args.metadata,
        missing_rate_threshold=args.missing_rate_threshold,
        dominant_value_threshold=args.dominant_value_threshold,
        low_cardinality_threshold=args.low_cardinality_threshold,
        feature_mode=args.feature_mode,
        min_non_missing_samples=args.min_non_missing_samples
    )