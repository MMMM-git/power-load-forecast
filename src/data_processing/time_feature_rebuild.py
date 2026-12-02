# -*- coding: utf-8 -*-
"""时间衍生特征重建：按时间戳计算时间特征数值"""

import re

import numpy as np
import pandas as pd

# 规则 -> 中文说明
RULE_LABELS = {
    "season": "季节（1春 2夏 3秋 4冬）",
    "weekday": "星期几（0=周一）",
    "hour": "小时（0-23）",
    "minute": "分钟（0-59）",
    "month": "月份（1-12）",
    "dayofyear": "年内第几天（1-366）",
    "is_weekend": "是否周末（0/1）",
    "is_holiday": "是否节假日（0/1，依据节假日清单）",
    "is_working_day": "是否工作日（周一~五且非节假日）",
    "is_working_time": "是否工作时段（8:00-18:00）",
}

# 每种规则可识别的列名（已归一化为小写 + 下划线）
RULE_ALIASES = {
    "season": ["season", "seasons", "季", "季节"],
    "weekday": ["weekday", "week_day", "dayofweek", "day_of_week", "week", "星期", "星期几"],
    "hour": ["hour", "hr", "hod", "hour_of_day", "小时"],
    "minute": ["minute", "min", "分"],
    "month": ["month", "mon", "月份"],
    "dayofyear": ["dayofyear", "day_of_year", "doy", "年积日"],
    "is_weekend": ["is_weekend", "weekend", "是否周末"],
    "is_holiday": ["holiday", "is_holiday", "isholiday", "is_vacation", "vacation",
                   "festival", "is_festival", "节假日", "是否节假日"],
    "is_working_day": ["is_working_day", "isworkingday", "working_day", "workday",
                       "is_workday", "isworkday", "work_day", "工作日", "是否工作日"],
    "is_working_time": ["is_working_time", "isworkingtime", "working_time", "worktime",
                        "work_time", "is_work_time", "工作时段", "是否工作时段"],
}

# 优先长别名匹配，避免 "work_time" 被 "work" 之类的前缀截断
_ALIAS_ORDER = sorted(
    ((alias, rule) for rule, aliases in RULE_ALIASES.items() for alias in aliases),
    key=lambda x: len(x[0]), reverse=True,
)

_ONEHOT_SUFFIX = ("_true", "_false", "_1", "_0", "_yes", "_no")


def normalize_feature_name(name: str) -> str:
    """列名归一化：小写、空格/连字符转下划线、合并重复下划线。"""
    s = str(name).strip().lower()
    s = s.replace(" ", "_").replace("-", "_").replace("（", "(").replace("）", ")")
    s = re.sub(r"[_]+", "_", s)
    return s.strip("_")


def detect_time_feature_rule(name: str):
    """按列名推断时间规则。

    返回 (rule, invert)：rule 为 None 表示无法识别；
    invert=True 表示该列是 one-hot 的“False/0”类（需取反）。
    例如 holiday_True -> ("is_holiday", False)；holiday_False -> ("is_holiday", True)。
    """
    s = normalize_feature_name(name)
    if not s:
        return None, False

    invert = False
    for suffix in _ONEHOT_SUFFIX:
        if s.endswith(suffix):
            invert = suffix in ("_false", "_0", "_no")
            s = s[: -len(suffix)].strip("_")
            # 前缀形式：True_holiday
            break
    for prefix in ("true_", "false_", "is_", "has_"):
        if s.startswith(prefix) and s not in ("is_holiday", "is_weekend", "isworkingday"):
            if prefix in ("false_",):
                invert = not invert
            s = s[len(prefix):]
            break

    for alias, rule in _ALIAS_ORDER:
        if s == alias:
            return rule, invert
    for alias, rule in _ALIAS_ORDER:
        if len(alias) >= 4 and (s.startswith(alias) or s.endswith(alias)):
            return rule, invert
    return None, False


def _compute_rule(dt: pd.Series, rule: str, holiday_set: set) -> pd.Series:
    """按规则计算目标序列（与 df 索引对齐、int 类型）。"""
    if rule == "season":
        month = dt.dt.month
        season = pd.Series(4, index=dt.index, dtype="int64")
        season[(month >= 3) & (month <= 5)] = 1
        season[(month >= 6) & (month <= 8)] = 2
        season[(month >= 9) & (month <= 11)] = 3
        return season
    if rule == "weekday":
        return dt.dt.weekday.astype("int64")
    if rule == "hour":
        return dt.dt.hour.astype("int64")
    if rule == "minute":
        return dt.dt.minute.astype("int64")
    if rule == "month":
        return dt.dt.month.astype("int64")
    if rule == "dayofyear":
        return dt.dt.dayofyear.astype("int64")

    date_str = dt.dt.strftime("%Y-%m-%d")
    holidays = set(holiday_set or ())
    # 节假日清单允许带时分秒，这里统一取日期部分
    holidays_norm = {str(h).strip()[:10] for h in holidays}
    is_holiday = date_str.isin(holidays_norm)
    wd = dt.dt.weekday

    if rule == "is_weekend":
        return (wd >= 5).astype("int64")
    if rule == "is_holiday":
        return is_holiday.astype("int64")
    if rule == "is_working_day":
        return ((wd.between(0, 4)) & (~is_holiday)).astype("int64")
    if rule == "is_working_time":
        hour = dt.dt.hour
        return ((hour >= 8) & (hour <= 18)).astype("int64")
    raise ValueError(f"不支持的时间规则：{rule}")


def fill_time_category_feature(df: pd.DataFrame,
                               out_col_name: str,
                               time_col: str,
                               holiday_set: set,
                               rule: str = None,
                               only_missing: bool = True,
                               return_stats: bool = False):
    """按时间戳重建某一列。

    :param rule: 规则名；None 时按列名自动识别
    :param only_missing: True 只补缺失值（保留已有观测值）；False 整列覆盖
    :return: df；return_stats=True 时返回 (df, stats)
    """
    if rule is None:
        rule, invert = detect_time_feature_rule(out_col_name)
        if rule is None:
            raise ValueError(
                f"无法从列名“{out_col_name}”识别时间规则，请手动指定，"
                f"可用规则：{list(RULE_LABELS.keys())}"
            )
    else:
        if rule not in RULE_LABELS:
            raise ValueError(f"不支持的时间规则：{rule}，可用：{list(RULE_LABELS.keys())}")
        invert = False

    dt = df[time_col]
    if not pd.api.types.is_datetime64_any_dtype(dt):
        dt = pd.to_datetime(dt, errors="coerce")
    computed = _compute_rule(dt, rule, holiday_set)
    if invert:
        computed = (1 - computed).astype("int64")

    existed = out_col_name in df.columns
    if not existed:
        df[out_col_name] = computed
        stats = {"rule": rule, "rule_label": RULE_LABELS[rule],
                 "filled": int(computed.notna().sum()), "mismatch": 0,
                 "missing_before": int(len(computed)), "created": True}
        return (df, stats) if return_stats else df

    old = df[out_col_name]
    if pd.api.types.is_numeric_dtype(old) or old.dtype == object:
        old_num = pd.to_numeric(old, errors="coerce")
    else:
        old_num = old
    missing_mask = old.isna() if pd.api.types.is_numeric_dtype(old) else old_num.isna()
    filled_mask = missing_mask & computed.notna()
    mismatch = int(((~missing_mask) & computed.notna() & (old_num != computed)).sum())

    if only_missing:
        df[out_col_name] = old.where(~missing_mask, computed)
    else:
        df[out_col_name] = computed

    stats = {"rule": rule, "rule_label": RULE_LABELS[rule],
             "filled": int(filled_mask.sum()), "mismatch": mismatch,
             "missing_before": int(missing_mask.sum()), "created": False}
    return (df, stats) if return_stats else df
