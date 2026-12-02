import pandas as pd
import numpy as np
from scipy.stats import mode
from src.core.utils import write_log
from src.data_processing.data_check import parse_freq_info
from src.data_processing.time_feature_rebuild import fill_time_category_feature
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def handle_collinear(df, collinear_groups, method="不处理"):
    log_msg = ""
    if method == "不处理" or len(collinear_groups) == 0:
        return df, "未做共线性处理"
    df_new = df.copy()
    for group in collinear_groups:
        if len(group) < 2:
            continue
        if method == "剔除冗余特征":
            keep_col = group[0]
            drop_cols = [c for c in group if c != keep_col]
            df_new = df_new.drop(columns=drop_cols, errors="ignore")
            log_msg += f"特征组 {group}：保留【{keep_col}】，剔除 {drop_cols}\n"
        elif method == "局部PCA":
            sub_df = df_new[group].copy()
            scaler = StandardScaler()
            sub_scaled = scaler.fit_transform(sub_df)
            pca = PCA(n_components=1)
            pc = pca.fit_transform(sub_scaled)
            pc_col_name = f"PCA_{'_'.join(group[:2])}"
            df_new[pc_col_name] = pc.flatten()
            df_new = df_new.drop(columns=group, errors="ignore")
            log_msg += f"特征组 {group}：PCA生成【{pc_col_name}】，方差占比：{pca.explained_variance_ratio_[0]:.4f}\n"
    return df_new, log_msg

def similar_day_fill(series: pd.Series, time_series: pd.Series):
    df_tmp = pd.DataFrame({"val": series, "time": time_series.copy()})
    df_tmp["weekday"] = df_tmp["time"].dt.weekday
    df_tmp["hour"] = df_tmp["time"].dt.hour
    df_tmp["minute"] = df_tmp["time"].dt.minute
    group_mean = df_tmp.groupby(["weekday", "hour", "minute"])["val"].transform("mean")
    return df_tmp["val"].fillna(group_mean)

def fill_mode(series: pd.Series):
    s = series.copy()
    valid = s.dropna()
    if len(valid) == 0:
        return s
    m = mode(valid, keepdims=True).mode[0]
    return s.fillna(m)

def run_preprocess(df_raw: pd.DataFrame,
                    time_col: str,
                    load_col: str,
                    feature_cols: list,
                    col_action: dict,
                    holiday_set: set,
                    task_dir: str,
                    manual_freq: str = None,
                    time_feature_rules: dict = None,
                    overwrite_time_feature: bool = False):
    df = df_raw.copy()
    raw_rows = len(df)
    feat_list = list(feature_cols)
    # ========== 固定格式解析：%Y-%m-%d %H:%M:%S，适配你当前数据 ==========
    df[time_col] = pd.to_datetime(df[time_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    nat_count = df[time_col].isna().sum()
    df = df.dropna(subset=[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"时间列解析全部失败！失败数量：{nat_count}，检查时间格式必须是 yyyy-MM-dd HH:mm:ss")
    log_lines = [f"原始样本：{raw_rows}，时间解析失败(NaT)：{nat_count}，有效行数：{len(df)}"]

    # 频次识别
    freq_res = parse_freq_info(df, time_col, user_freq=manual_freq)
    freq_str = freq_res["freq"]
    freq_msg = freq_res["tip"]
    # pandas 2.2+ 已移除 "T/H" 等大写别名，这里统一映射为小写规范写法
    freq_map = {"15min": "15min", "30min": "30min", "1h": "h", "h": "h",
                "H": "h", "1d": "D", "D": "D"}
    if manual_freq and manual_freq in freq_map:
        freq_str = freq_map[manual_freq]
        freq_msg += f" | 手动指定频次：{manual_freq}"
    elif freq_str in freq_map:
        freq_str = freq_map[freq_str]
    else:
        freq_str = "h"
        freq_msg += " | 识别异常，默认1h"
    log_lines.insert(0, freq_msg)

    # 补全连续时间轴（核心时序对齐，times全程保持datetime）
    if "补全标准连续时间索引" in col_action.values():
        df_agg = df.groupby(time_col, as_index=False).mean(numeric_only=True)
        start_dt = df_agg[time_col].min()
        end_dt = df_agg[time_col].max()
        std_idx = pd.date_range(start=start_dt, end=end_dt, freq=freq_str, name=time_col)
        df_std = pd.DataFrame({time_col: std_idx})
        df = pd.merge(df_std, df_agg, on=time_col, how="left")
        log_lines.append(f"✅ 补全连续时间轴，频率 {freq_str}")

    if "重复时间戳去重，冲突值标记NaN" in col_action.values():
        df = df.drop_duplicates(time_col, keep="first").reset_index(drop=True)
        log_lines.append("✅ 重复时间去重")

    global_keys = {
        "补全标准连续时间索引", "重复时间戳去重，冲突值标记NaN",
        "剔除大面积缺失时段", "单点毛刺IQR过滤插值", "剔除连续故障异常段",
        "保留异常、新增is_special_event标记", "统一时区UTC+8，去除夏令时",
        "负荷一阶差分（ARIMA）", "PCA降维"
    }

    # 按列缺失填充
    for col, action in col_action.items():
        if col in global_keys or col not in df.columns:
            continue
        if action == "保留NaN":
            log_lines.append(f"ℹ️ {col}：保留缺失")
            continue
        if action == "根据时间戳重新计算填充":
            rule = (time_feature_rules or {}).get(col)
            try:
                df, stat = fill_time_category_feature(
                    df, col, time_col, holiday_set,
                    rule=rule, only_missing=not overwrite_time_feature, return_stats=True,
                )
                msg = f"✅ {col}：按时间规则【{stat['rule_label']}】补全 {stat['filled']} 个缺失值"
                if stat["created"]:
                    msg = f"✅ {col}：按时间规则【{stat['rule_label']}】新建整列"
                if stat["mismatch"] > 0:
                    msg += f"；已有值与重算结果不一致 {stat['mismatch']} 处（未覆盖）"
                log_lines.append(msg)
            except Exception as e:
                log_lines.append(f"⚠️ {col}：时间重算失败并跳过（{e}）")
        elif action == "线性时序插值":
            df = df.set_index(time_col)
            df[col] = df[col].interpolate(method="time")
            df = df.reset_index(names=time_col)
            log_lines.append(f"✅ {col}：时序插值")
        elif action == "相似日同期填充（负荷）":
            df[col] = similar_day_fill(df[col], df[time_col])
            log_lines.append(f"✅ {col}：相似日填充")
        elif action == "KNN时序填充（气象）":
            df[col] = df[col].rolling(window=6, center=True).mean()
            log_lines.append(f"✅ {col}：滚动均值填充")
        elif action == "众数填充":
            df[col] = fill_mode(df[col])
            log_lines.append(f"✅ {col}：众数填充")
        elif action == "中位数填充":
            df[col] = df[col].fillna(df[col].median())
            log_lines.append(f"✅ {col}：中位数填充")
        elif action == "均值填充":
            df[col] = df[col].fillna(df[col].mean())
            log_lines.append(f"✅ {col}：均值填充")
        elif action == "向下填充(ffill)":
            df[col] = df[col].ffill()
            log_lines.append(f"✅ {col}：ffill")
        elif action == "向上填充(bfill)":
            df[col] = df[col].bfill()
            log_lines.append(f"✅ {col}：bfill")
        elif action == "删除缺失行":
            df = df.dropna(subset=[col]).reset_index(drop=True)
            log_lines.append(f"✅ {col}：删除缺失行")

    # 全局异常、变换
    window_map = {"15min": 12, "30min": 6, "h": 6, "1h": 6, "D": 7, "1d": 7}
    roll_win = window_map.get(freq_str, 12)
    if "剔除大面积缺失时段" in col_action.values():
        miss_thresh = 0.1
        row_miss = df[feat_list + [load_col]].isna().sum(axis=1)
        df = df[row_miss / len(feat_list + [load_col]) < miss_thresh].reset_index(drop=True)
        log_lines.append("✅ 剔除大面积缺失样本")
    if "单点毛刺IQR过滤插值" in col_action.values():
        q1 = df[load_col].rolling(roll_win, center=True).quantile(0.25)
        q3 = df[load_col].rolling(roll_win, center=True).quantile(0.75)
        iqr = q3 - q1
        out_mask = (df[load_col] < q1 - 1.5*iqr) | (df[load_col] > q3 + 1.5*iqr) | (df[load_col] < 0)
        df.loc[out_mask, load_col] = np.nan
        df = df.set_index(time_col)
        df[load_col] = df[load_col].interpolate(method="time")
        df = df.reset_index(names=time_col)
        log_lines.append("✅ 毛刺过滤插值")
    if "剔除连续故障异常段" in col_action.values():
        q1 = df[load_col].rolling(roll_win, center=True).quantile(0.25)
        q3 = df[load_col].rolling(roll_win, center=True).quantile(0.75)
        iqr = q3 - q1
        out_mask = (df[load_col] < q1 - 1.5*iqr) | (df[load_col] > q3 + 1.5*iqr) | (df[load_col] < 0)
        df = df[~out_mask].reset_index(drop=True)
        log_lines.append("✅ 剔除异常段")
    if "保留异常、新增is_special_event标记" in col_action.values():
        q1 = df[load_col].rolling(roll_win, center=True).quantile(0.25)
        q3 = df[load_col].rolling(roll_win, center=True).quantile(0.75)
        iqr = q3 - q1
        out_mask = (df[load_col] < q1 - 1.5*iqr) | (df[load_col] > q3 + 1.5*iqr) | (df[load_col] < 0)
        df["is_special_event"] = out_mask.astype(int)
        if "is_special_event" not in feat_list:
            feat_list.append("is_special_event")
        log_lines.append("✅ 新增异常标记")
    if "统一时区UTC+8，去除夏令时" in col_action.values():
        df[time_col] = df[time_col].dt.tz_localize(None)
        log_lines.append("✅ 去除时区")
    if "负荷一阶差分（ARIMA）" in col_action.values():
        df[load_col] = df[load_col].diff()
        df = df.iloc[1:].reset_index(drop=True)
        log_lines.append("✅ 负荷一阶差分")
    if "PCA降维" in col_action.values():
        if len(feat_list)>=2:
            pca = PCA(n_components=min(3, len(feat_list)))
            sub = df[feat_list].dropna()
            pc_arr = pca.fit_transform(sub)
            pc_df = pd.DataFrame(pc_arr, columns=[f"pc_{i+1}" for i in range(pc_arr.shape[1])], index=sub.index)
            df = pd.concat([df, pc_df], axis=1)
            feat_list = [f"pc_{i+1}" for i in range(pc_arr.shape[1])]
            log_lines.append("✅ PCA降维")

    log_lines.append(f"预处理后样本：{len(df)}")
    for line in log_lines:
        write_log(task_dir, line)
    # 兜底：再次锁定时间列为datetime，防止类型漂移
    df[time_col] = pd.to_datetime(df[time_col], format="%Y-%m-%d %H:%M:%S")
    return df.reset_index(drop=True)
