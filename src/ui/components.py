import traceback

import numpy as np
import streamlit as st


def show_error(title: str, exc: Exception) -> None:
    st.error(f"{title}失败：{type(exc).__name__}: {exc}")
    with st.expander("查看详细堆栈", expanded=False):
        st.code(traceback.format_exc())


def render_metrics(metrics: dict) -> None:
    cols = st.columns(4)
    pairs = [
        ("MAE", metrics.get("MAE")),
        ("RMSE", metrics.get("RMSE")),
        ("MAPE(%)", metrics.get("MAPE(%)")),
        ("R2", metrics.get("R2")),
    ]
    for col, (name, value) in zip(cols, pairs):
        is_missing = value is None or (
            isinstance(value, float) and np.isnan(value)
        )
        col.metric(name, "—" if is_missing else value)
