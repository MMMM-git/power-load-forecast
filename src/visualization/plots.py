import plotly.graph_objects as go


def build_load_overview(times, values) -> go.Figure:
    fig = go.Figure(go.Scattergl(
        x=times,
        y=values,
        mode="lines",
        name="负荷",
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=30, b=10),
        title="负荷序列概览",
    )
    return fig


def build_pred_fig(res: dict, title: str | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=res["time"], y=res["y_true"], name="真实负荷",
        line=dict(color="#1f4e79", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=res["time"], y=res["y_pred"], name="预测负荷",
        line=dict(color="#f08c2e", width=2),
    ))
    if res["future_time"] is not None:
        fig.add_trace(go.Scatter(
            x=res["future_time"], y=res["future_pred"], name="未来外推",
            line=dict(color="#c0392b", width=2, dash="dash"),
        ))
    fig.update_layout(
        title=title or f"{res['model']} 预测结果",
        height=430,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    return fig


def build_loss_fig(info: dict) -> go.Figure:
    history = info["history"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history["epoch"], y=history["train_loss"], name="训练损失",
        mode="lines+markers", line=dict(color="#1f4e79"),
    ))
    if any(value is not None for value in history["val_loss"]):
        fig.add_trace(go.Scatter(
            x=history["epoch"], y=history["val_loss"], name="验证损失",
            mode="lines+markers", line=dict(color="#f08c2e"),
        ))
    if info.get("best_epoch"):
        fig.add_vline(
            x=info["best_epoch"], line_dash="dash", line_color="#2e7d32",
            annotation_text=f"最优轮次 {info['best_epoch']}",
            annotation_position="top right",
        )
    loss_name = info.get("loss_scale") or "MSE"
    fig.update_layout(
        title=f"LSTM 训练曲线（{loss_name}，标准化尺度）",
        height=350,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def build_residual_fig(res: dict) -> go.Figure:
    residual = res["y_true"] - res["y_pred"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=res["time"], y=residual, name="残差", marker_color="#7f8c8d",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#c0392b")
    fig.update_layout(
        title="残差（真实 - 预测）",
        height=280,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig
