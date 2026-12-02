import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

def diagnose_correlation(df, feature_cols, threshold=0.8, method="spearman"):
    """
    诊断高相关特征对
    :param df: 数据表
    :param feature_cols: 特征列表
    :param threshold: 相关系数阈值
    :param method: 相关系数方法，spearman / pearson
    :return: corr_matrix, high_corr_pairs
    """
    corr = df[feature_cols].corr(method=method)
    high_corr_pairs = []
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            c_val = corr.iloc[i, j]
            if abs(c_val) >= threshold:
                high_corr_pairs.append({
                    "col1": corr.columns[i],
                    "col2": corr.columns[j],
                    "corr": round(c_val, 4)
                })
    # 按相关绝对值降序
    high_corr_pairs.sort(key=lambda x: abs(x["corr"]), reverse=True)
    return corr, high_corr_pairs

def calc_vif(df, feature_cols):
    """计算VIF方差膨胀因子"""
    X = df[feature_cols].dropna()
    if X.shape[0] < 10 or X.shape[1] < 1:
        return pd.DataFrame()
    try:
        vif_values = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
        vif_df = pd.DataFrame({
            "feature": feature_cols,
            "VIF": vif_values
        })
        return vif_df
    except Exception:
        return pd.DataFrame()
