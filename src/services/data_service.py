import io

import pandas as pd

from src.config.ui_config import TIME_FORMATS


def guess_time_col(columns) -> int:
    for i, column in enumerate(columns):
        normalized = str(column).lower()
        if normalized in ("times", "time", "datetime", "date", "时间", "日期", "时间戳"):
            return i
    for i, column in enumerate(columns):
        if "time" in str(column).lower() or "时间" in str(column):
            return i
    return 0


def guess_load_col(columns) -> int:
    for i, column in enumerate(columns):
        normalized = str(column).lower()
        if normalized in ("load", "power", "y", "负荷", "用电量"):
            return i
    for i, column in enumerate(columns):
        if "load" in str(column).lower() or "负荷" in str(column):
            return i
    return 0


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))

    last_error = None
    for encoding in ("utf-8-sig", "gbk", "utf-8", "gb2312"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 编码无法识别：{last_error}")


def parse_time_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    best = None
    best_ratio = 0.0
    for fmt in TIME_FORMATS:
        try:
            parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        except (ValueError, TypeError):
            continue
        ratio = float(parsed.notna().mean())
        if ratio > best_ratio:
            best, best_ratio = parsed, ratio
        if ratio >= 0.99:
            break
    if best is None or best_ratio < 0.5:
        best = pd.to_datetime(series, errors="coerce", format="mixed")
    return best


def normalize_time(df: pd.DataFrame, time_col: str) -> tuple[pd.DataFrame, int]:
    parsed = parse_time_series(df[time_col])
    nat_count = int(parsed.isna().sum())
    result = df.assign(**{time_col: parsed}).dropna(subset=[time_col])
    result = result.sort_values(time_col).reset_index(drop=True)
    return result, nat_count


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    result = df.copy()
    if "hour" not in result.columns:
        result["hour"] = result[time_col].dt.hour
    if "weekday" not in result.columns:
        result["weekday"] = result[time_col].dt.weekday
    if "month" not in result.columns:
        result["month"] = result[time_col].dt.month
    return result


def infer_freq(times: pd.Series) -> str:
    delta = pd.Series(times).diff().dropna().median()
    if pd.isna(delta) or delta.total_seconds() <= 0:
        return "h"
    minutes = delta.total_seconds() / 60
    if minutes <= 16:
        return "15min"
    if minutes <= 31:
        return "30min"
    if minutes <= 90:
        return "h"
    return "D"


def to_bytes_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")
