import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings("ignore")

# 频次 -> 一天内条数、每条间隔
FREQ_MAP = {
    "15min": {"points_per_day": 96, "delta": pd.Timedelta("15min")},
    "30min": {"points_per_day": 48, "delta": pd.Timedelta("30min")},
    "h": {"points_per_day": 24, "delta": pd.Timedelta("1h")},
    "D": {"points_per_day": 1, "delta": pd.Timedelta("1D")},
}

# ===================== 新增：相关性辅助函数 =====================
def calc_spearman_corr(df, feature_cols):
    """计算Spearman相关矩阵"""
    return df[feature_cols].corr(method="spearman")

def find_high_corr_spearman_pairs(corr_matrix, threshold=0.8):
    """找出Spearman高相关特征对，去重、不重复（i<j）"""
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if abs(r) >= threshold:
                pairs.append({
                    "f1": cols[i],
                    "f2": cols[j],
                    "spearman_r": round(r,4)
                })
    # 按相关系数绝对值降序排序
    pairs.sort(key=lambda x: abs(x["spearman_r"]), reverse=True)
    return pairs

def cluster_corr_pairs(pairs):
    """把两两高相关对聚成特征组，例如 [Min, Avg, Max] 合并为一组"""
    groups = []
    for p in pairs:
        f1, f2 = p["f1"], p["f2"]
        merged = {f1, f2}
        while True:
            matching_groups = [g for g in groups if g & merged]
            if not matching_groups:
                break
            for group in matching_groups:
                merged.update(group)
            groups = [g for g in groups if not g & merged]
        groups.append(merged)
    return [sorted(list(g)) for g in groups if len(g)>=2]
# ==============================================================

def parse_freq_info(df_raw, time_col, user_freq=None):
    """
    适配固定格式：%Y-%m-%d %H:%M:%S，时间自带时分，不再处理纯日期兜底
    """
    if user_freq is not None and user_freq != "自动识别":
        return {"freq": user_freq, "delta_median": None, "tip": "✅ 使用用户手动指定频次"}
    # 临时解析，使用固定格式
    df_tmp = df_raw.copy()
    df_tmp["_tmp_dt"] = pd.to_datetime(df_tmp[time_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df_tmp = df_tmp.dropna(subset=["_tmp_dt"])
    if len(df_tmp) < 2:
        return {"freq": None, "delta_median": None, "tip": "❌ 数据太少，无法计算频次"}
    delta = df_tmp["_tmp_dt"].diff().dropna()
    delta_median = delta.median()
    day_samples = pd.Timedelta("1d") / delta_median
    if abs(day_samples - 96) < 1:
        freq = "15min"
    elif abs(day_samples - 48) < 1:
        freq = "30min"
    elif abs(day_samples - 24) < 1:
        freq = "h"
    elif abs(day_samples - 1) < 1:
        freq = "D"
    else:
        freq = None
    tip = f"✅ 间隔识别：间隔={delta_median}，识别频次={freq}"
    return {"freq": freq, "delta_median": delta_median, "tip": tip}


def basic_check(df_raw, time_col, load_col, feature_cols, user_freq=None, corr_threshold=0.8):
    df = df_raw.copy()
    freq_res = parse_freq_info(df, time_col, user_freq=user_freq)
    freq = freq_res["freq"]

    # 【重点修改】统一使用固定格式解析时间，不再用%Y%m%d，删掉 reconstruct_datetime 调用
    df[time_col] = pd.to_datetime(df[time_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=[time_col])

    # 重复时间戳统计
    dup_df = df[df.duplicated(subset=[time_col], keep=False)]
    dup_time_cnt = len(dup_df)

    # 缺失统计：基于解析后的真实时间
    all_check_cols = [load_col] + feature_cols
    col_missing = {}
    missing_positions = {}
    for c in all_check_cols:
        nan_mask = df[c].isna()
        nan_cnt = int(nan_mask.sum())
        pos_list = df.loc[nan_mask, time_col].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        col_missing[c] = {"count": nan_cnt}
        missing_positions[c] = pos_list

    # 时间连续性检查
    start_t = df[time_col].min()
    end_t = df[time_col].max()
    missing_ts = []
    if freq is not None:
        try:
            full_range = pd.date_range(start=start_t, end=end_t, freq=freq)
            actual_ts = set(df[time_col])
            missing_ts = [t for t in full_range if t not in actual_ts]
        except Exception:
            missing_ts = []
    integrity = {
        "freq_info": freq_res["tip"],
        "stats": {
            "start_time": str(start_t),
            "end_time": str(end_t),
            "total_points": len(df),
            "dup_time_cnt": dup_time_cnt,
            "time_missing_cnt": len(missing_ts),
            "time_missing_list": [str(x) for x in missing_ts[:20]]
        },
        "col_missing": col_missing,
        "missing_positions": missing_positions,
        "warn": len(missing_ts) > 0 or dup_time_cnt > 0,
        "warn_msg": ""
    }
    warn_tip_list = []
    if len(missing_ts) > 0:
        warn_tip_list.append(f"时间轴存在 {len(missing_ts)} 个缺失时刻")
    if dup_time_cnt > 0:
        warn_tip_list.append(f"存在 {dup_time_cnt} 条重复时间戳")
    integrity["warn_tip"] = "；".join(warn_tip_list) if warn_tip_list else "时间轴连续完整、无重复时间戳"

    # ========== 异常值检验（3σ） ==========
    load_series = df[load_col].dropna()
    outlier_cnt = 0
    outlier_index = []
    fig_outlier = go.Figure()
    if len(load_series) > 0:
        mu, sigma = load_series.mean(), load_series.std()
        upper = mu + 3 * sigma
        lower = mu - 3 * sigma
        outlier_mask = (df[load_col] > upper) | (df[load_col] < lower)
        outlier_cnt = int(outlier_mask.sum())
        outlier_index = df.loc[outlier_mask, time_col].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        fig_outlier.add_trace(go.Scatter(x=df[time_col], y=df[load_col], name="负荷", line=dict(color="#3388dd")))
        fig_outlier.add_trace(go.Scatter(
            x=df.loc[outlier_mask, time_col],
            y=df.loc[outlier_mask, load_col],
            mode="markers", name="异常值", marker=dict(color="red", size=6)
        ))
    fig_outlier.update_layout(title="负荷序列及3σ异常标记", xaxis_title="时间", yaxis_title="负荷")
    outlier = {
        "stats": {"outlier_count": outlier_cnt, "outlier_index": outlier_index},
        "warn": outlier_cnt > 0,
        "warn_msg": f"检测到 {outlier_cnt} 个负荷异常值（3σ准则）" if outlier_cnt > 0 else "无异常值",
        "fig_outlier": fig_outlier
    }

    # ========== 一致性校验 ==========
    consistency_warn = False
    consistency_msg = "数据一致性校验通过"
    load_notna = df[load_col].dropna()
    if len(load_notna) > 0 and (load_notna < 0).any():
        consistency_warn = True
        consistency_msg = "警告：负荷存在负值，不符合物理含义"
    consistency = {"warn": consistency_warn, "warn_msg": consistency_msg}

    # ========== STL分解 + ADF平稳性检验 ==========
    adf_p = np.nan
    fig_stl = None
    if freq is not None:
        try:
            from statsmodels.tsa.seasonal import STL
            ts_df = df.set_index(time_col)[load_col].asfreq(freq).dropna()
            if len(ts_df) >= 50:
                period_map = {"15min":96, "30min":48, "h":24, "1h":24, "D":7, "1d":7}
                stl_period = period_map.get(freq, 24)
                stl = STL(ts_df, period=stl_period)
                res = stl.fit()
                adf_p = adfuller(ts_df)[1]
                fig_stl = go.Figure()
                fig_stl.add_trace(go.Scatter(x=ts_df.index, y=res.observed, name="原始序列"))
                fig_stl.add_trace(go.Scatter(x=ts_df.index, y=res.trend, name="趋势"))
                fig_stl.add_trace(go.Scatter(x=ts_df.index, y=res.seasonal, name="季节"))
                fig_stl.add_trace(go.Scatter(x=ts_df.index, y=res.resid, name="残差"))
                fig_stl.update_layout(title="STL时序分解", height=500)
        except Exception:
            pass
    ts_stationary = {
        "adf_p": adf_p,
        "warn": adf_p > 0.05 if not np.isnan(adf_p) else False,
        "warn_msg": (f"ADF p={adf_p:.4f}，序列非平稳" if not np.isnan(adf_p) and adf_p > 0.05
                     else (f"ADF p={adf_p:.4f}，序列平稳" if not np.isnan(adf_p) else "频次识别失败，跳过STL&ADF检验")),
        "fig_stl": fig_stl
    }

    # ========== 相关性 & VIF & 高相关分组 ==========
    from src.data_processing.corr_diagnose import diagnose_correlation, calc_vif
    fig_corr = go.Figure()
    vif_df = pd.DataFrame()
    vif_warn = False
    corr_df = pd.DataFrame()
    corr_pairs = []
    corr_feature_groups = []
    if len(all_check_cols) >= 1:
        try:
            corr_df, _ = diagnose_correlation(df, all_check_cols, threshold=corr_threshold, method="spearman")
            corr_pairs = find_high_corr_spearman_pairs(corr_df, threshold=corr_threshold)
            corr_feature_groups = cluster_corr_pairs(corr_pairs)
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_df.values, x=corr_df.columns, y=corr_df.columns,
                colorscale="RdBu", zmin=-1, zmax=1
            ))
            fig_corr.update_layout(title="Spearman相关系数热力图")
        except Exception:
            pass
    if len(feature_cols) >= 1:
        vif_df = calc_vif(df, feature_cols)
        if not vif_df.empty:
            vif_warn = (vif_df["VIF"] > 10).any()
    collinear = {
        "fig_corr": fig_corr,
        "vif_df": vif_df,
        "warn": vif_warn,
        "warn_msg": "存在VIF>10，多重共线性风险" if vif_warn else "VIF正常，无明显多重共线性",
        "corr_matrix": corr_df,
        "corr_pairs": corr_pairs,
        "corr_feature_groups": corr_feature_groups
    }
    return {
        "integrity": integrity,
        "outlier": outlier,
        "consistency": consistency,
        "ts_stationary": ts_stationary,
        "collinear": collinear
    }
