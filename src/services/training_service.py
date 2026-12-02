import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.core.metrics import calc_metrics
from src.config.ui_config import SCALER_LABELS
from src.models import MODEL_MAP
from src.services.data_service import infer_freq


MODEL_KEY = {
    "LSTM": "LSTM",
    "LightGBM": "LGBM",
    "SVM": "SVM",
    "ARIMA": "ARIMA",
}

TRAIN_LOG_DIR = os.path.join("outputs", "train_logs")


def prepare_frame(df, time_col, load_col, feature_cols):
    result = df.copy()
    result[time_col] = pd.to_datetime(result[time_col], errors="coerce")
    result = result.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
    result[load_col] = pd.to_numeric(result[load_col], errors="coerce")
    result = result.dropna(subset=[load_col]).reset_index(drop=True)

    for column in feature_cols:
        if column in result.columns and column not in (time_col, load_col):
            result[column] = pd.to_numeric(result[column], errors="coerce")

    features = [
        column for column in feature_cols
        if column in result.columns
        and column not in (time_col, load_col)
        and result[column].notna().any()
    ]
    if features:
        result[features] = result[features].ffill().bfill()
    return result, features


def save_train_log(result):
    try:
        os.makedirs(TRAIN_LOG_DIR, exist_ok=True)
        path = os.path.join(
            TRAIN_LOG_DIR,
            f"train_{datetime.now():%Y%m%d}.log",
        )
        with open(path, "a", encoding="utf-8") as log_file:
            log_file.write(result.get("log", "") + "\n" + "-" * 72 + "\n")
        return path
    except Exception:
        return None


def resolve_split(times, n, train_ratio, split_mode="ratio", split_time=None):
    if not isinstance(times, pd.Series):
        times = pd.Series(pd.to_datetime(times))
    times = pd.to_datetime(times).reset_index(drop=True)

    if split_mode == "time":
        if split_time is None:
            raise ValueError("选择“按指定时间点切分”时需要指定切分时间")
        timestamp = pd.Timestamp(split_time)
        n_train = int(np.searchsorted(times.to_numpy(), np.datetime64(timestamp)))
        if n_train < 10 or n_train > n - 2:
            raise ValueError(
                f"切分点 {timestamp:%Y-%m-%d %H:%M} 落在边界：训练 {n_train} 条、"
                f"测试 {n - n_train} 条，需保证训练 ≥10 且测试 ≥2 条"
            )
        return n_train, f"按指定时间点切分（切点 {timestamp:%Y-%m-%d %H:%M}）"

    n_train = max(10, min(n - 2, int(n * train_ratio)))
    if split_mode != "day":
        return n_train, (
            f"按比例切分（{train_ratio:.0%}，"
            f"切点 {times.iloc[n_train]:%Y-%m-%d %H:%M}）"
        )

    date_change = times.dt.normalize().diff() != pd.Timedelta(0)
    bounds = [
        int(index) for index in np.where(date_change.to_numpy())[0]
        if 10 <= index <= n - 2
    ]
    if not bounds:
        return n_train, (
            "数据内无日界可切，已回退按比例"
            f"（切点 {times.iloc[n_train]:%Y-%m-%d %H:%M}）"
        )
    lower = [index for index in bounds if index <= n_train]
    n_train = max(lower) if lower else min(bounds)
    return n_train, f"按整日界切分（切点 {times.iloc[n_train]:%Y-%m-%d %H:%M}）"


def _make_scalers(kind):
    if kind == "minmax":
        return MinMaxScaler(), MinMaxScaler()
    if kind == "none":
        return None, None
    return StandardScaler(), StandardScaler()


def _arima_rolling_predict(result, y_test_true):
    predictions = []
    current = result
    try:
        for actual in y_test_true:
            step = float(np.asarray(
                current.forecast(steps=1),
                dtype=float,
            ).ravel()[0])
            predictions.append(step)
            current = current.append(
                np.asarray([actual], dtype=float),
                refit=False,
            )
        return np.asarray(predictions, dtype=float), "滚动一步预测"
    except Exception:
        forecast = np.asarray(
            result.forecast(steps=len(y_test_true)),
            dtype=float,
        ).ravel()
        return forecast, "多步外推（滚动预测失败后的兜底）"


def train_and_predict(
    model_name,
    params,
    df,
    time_col,
    load_col,
    feature_cols,
    train_ratio,
    forecast_len=0,
    scaler_kind="zscore",
    split_mode="ratio",
    split_time=None,
    progress_cb=None,
    load_scaled=True,
):
    frame, features = prepare_frame(
        df,
        time_col,
        load_col,
        feature_cols,
    )
    n = len(frame)
    if n < 40:
        raise ValueError(f"有效样本仅 {n} 条，至少需要 40 条才能建模")

    times = pd.to_datetime(frame[time_col]).reset_index(drop=True)
    n_train, split_note = resolve_split(
        times,
        n,
        train_ratio,
        split_mode,
        split_time,
    )
    if n_train < 10 or n - n_train < 2:
        raise ValueError("训练集或测试集样本过少，请调整训练集比例或切分方式")

    y = frame[load_col].to_numpy(dtype=float)
    x = (
        frame[features].to_numpy(dtype=float)
        if features
        else np.zeros((n, 0))
    )

    y_true = y[n_train:]
    test_times = times.iloc[n_train:].reset_index(drop=True)
    train_info = None
    future_times = None
    future_pred = None
    eval_mode = "一步预测（使用真实特征）"

    if model_name == "ARIMA":
        _, y_scaler = _make_scalers(
            "none" if not load_scaled or scaler_kind == "none" else scaler_kind
        )
        if y_scaler is None:
            y_fit = y[:n_train]
            y_test = y[n_train:]

            def invert(values):
                return np.asarray(values, dtype=float).ravel()
        else:
            y_scaler.fit(y[:n_train].reshape(-1, 1))
            y_fit = y_scaler.transform(
                y[:n_train].reshape(-1, 1)
            ).ravel()
            y_test = y_scaler.transform(
                y[n_train:].reshape(-1, 1)
            ).ravel()

            def invert(values):
                return y_scaler.inverse_transform(
                    np.asarray(values, dtype=float).reshape(-1, 1)
                ).ravel()

        model = MODEL_MAP[MODEL_KEY[model_name]](params)
        model.fit(None, pd.Series(y_fit))
        scaled_pred, eval_mode = _arima_rolling_predict(
            model.result,
            y_test_true=y_test,
        )
        y_pred = invert(scaled_pred)
        if forecast_len > 0:
            frequency = infer_freq(times)
            future_pred = invert(np.asarray(
                model.result.forecast(steps=int(forecast_len)),
                dtype=float,
            ).ravel())
            future_times = pd.date_range(
                start=times.iloc[-1],
                periods=int(forecast_len) + 1,
                freq=frequency,
            )[1:]
    else:
        if x.shape[1] == 0:
            raise ValueError("该模型至少需要 1 个数值特征列，请勾选影响因素或开启时间特征")
        if model_name == "LSTM" and n_train <= params["seq_len"] + 1:
            raise ValueError("训练样本不足以构造序列窗口，请减少序列长度或降低训练集比例")

        xs = np.asarray(x, dtype=float).copy()
        x_scaler = (
            _make_scalers(scaler_kind)[0]
            if scaler_kind != "none"
            else None
        )
        if x_scaler is not None:
            sub = np.asarray(xs, dtype=float)
            xs[:n_train, :] = x_scaler.fit_transform(
                sub[:n_train]
            )
            if n_train < len(xs):
                xs[n_train:, :] = x_scaler.transform(
                    sub[n_train:]
                )

        y_scaler = (
            _make_scalers(scaler_kind)[1]
            if load_scaled and scaler_kind != "none"
            else None
        )
        if y_scaler is None:
            ys = np.asarray(y, dtype=float)
        else:
            y_scaled_train = y_scaler.fit_transform(
                y[:n_train].reshape(-1, 1)
            ).ravel()
            y_scaled_test = y_scaler.transform(
                y[n_train:].reshape(-1, 1)
            ).ravel()
            ys = np.concatenate([y_scaled_train, y_scaled_test])

        model = MODEL_MAP[MODEL_KEY[model_name]](params)
        if progress_cb is not None:
            model.progress_cb = progress_cb
        model.fit(xs[:n_train], ys[:n_train])

        if model_name == "LSTM":
            model.X_train_end = xs[n_train - params["seq_len"]:n_train]
            out_steps = int(params.get("out_steps", 1))
            if out_steps > 1:
                origins = list(range(n_train, n, out_steps))
                blocks = model.predict_blocks(xs, origins, out_steps)
                pred_block = np.full(n - n_train, np.nan, dtype=float)
                for index, origin in enumerate(origins):
                    start = origin - n_train
                    count = min(out_steps, (n - n_train) - start)
                    if count > 0:
                        pred_block[start:start + count] = np.asarray(
                            blocks[index],
                            dtype=float,
                        )[:count]
                pred_scaled = pred_block
                valid = ~np.isnan(pred_block)
                eval_mode = f"{out_steps} 步分块滚动预测（块起点用真实历史特征）"
            else:
                pred_scaled = np.asarray(
                    model.predict(xs[n_train:]),
                    dtype=float,
                ).ravel()
                valid = np.ones(len(y_true), dtype=bool)
                eval_mode = "一步预测（使用真实特征）"

            train_info = {
                "history": model.history,
                "best_epoch": model.best_epoch,
                "trained_epochs": model.trained_epochs,
                "final_epochs": model.final_epochs,
                "refit_full": model.refit_full,
                "early_stopped": model.early_stopped,
                "best_val_loss": model.best_val_loss,
                "n_train_samples": model.n_train_samples,
                "n_val_samples": model.n_val_samples,
                "loss_scale": model.loss_name,
                "out_steps": out_steps,
                "num_layers": model.num_layers,
                "hidden_sizes": list(model.hidden_sizes),
                "bidirectional": model.bidirectional,
                "optimizer": model.optimizer_name,
                "lr_scheduler": model.scheduler_name,
            }
        else:
            pred_scaled = np.asarray(
                model.predict(xs[n_train:]),
                dtype=float,
            ).ravel()
            valid = np.ones(len(y_true), dtype=bool)

        if y_scaler is None:
            y_pred = np.asarray(pred_scaled, dtype=float).ravel()
        else:
            y_pred = y_scaler.inverse_transform(
                np.asarray(pred_scaled, dtype=float).reshape(-1, 1)
            ).ravel()

        if model_name == "LSTM" and int(params.get("out_steps", 1)) > 1:
            y_true = np.asarray(y_true, dtype=float)[valid]
            y_pred = y_pred[valid]
            test_times = test_times[valid]

    y_pred = y_pred[:len(y_true)]
    metrics = calc_metrics(y_true, y_pred)
    param_text = ", ".join(f"{key}={value}" for key, value in dict(params).items())
    log_lines = [
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {model_name} 训练完成｜{eval_mode}",
        (
            f"  切分：{split_note}，训练 {n_train} 条 / 测试 {n - n_train} 条"
            f"（训练段 {times.iloc[0]:%Y-%m-%d %H:%M} → "
            f"{times.iloc[n_train - 1]:%Y-%m-%d %H:%M}；"
            f"测试段 {times.iloc[n_train]:%Y-%m-%d %H:%M} → "
            f"{times.iloc[-1]:%Y-%m-%d %H:%M}）"
        ),
        f"  归一化：{SCALER_LABELS.get(scaler_kind, scaler_kind)}（仅训练段拟合）",
        f"  参数：{param_text}",
    ]
    if train_info:
        log_lines.append(
            f"  训练：共 {train_info['trained_epochs']} 轮"
            f"（最优第 {train_info['best_epoch']} 轮，"
            f"早停={'是' if train_info['early_stopped'] else '否'}），"
            f"验证集 {train_info['n_val_samples']} 条，"
            f"重训 {train_info.get('final_epochs', 0)} 轮，"
            f"损失 {train_info['loss_scale']}"
        )
    else:
        log_lines.append("  训练：无早停机制（非 LSTM 模型，直接拟合训练段）")
    log_lines.append(
        f"  指标：MAE={metrics['MAE']:.4f}｜MSE={metrics['MSE']:.4f}"
        f"｜RMSE={metrics['RMSE']:.4f}"
        f"｜MAPE={metrics['MAPE(%)']:.2f}%｜R2={metrics['R2']:.4f}"
    )

    return {
        "model": model_name,
        "eval_mode": eval_mode,
        "scaler": SCALER_LABELS.get(scaler_kind, scaler_kind),
        "split_mode": split_mode,
        "split_note": split_note,
        "n_train": n_train,
        "log": "\n".join(log_lines),
        "train_ratio": train_ratio,
        "params": dict(params),
        "time": test_times.to_numpy(),
        "y_true": np.asarray(y_true, dtype=float),
        "y_pred": np.asarray(y_pred, dtype=float),
        "metrics": metrics,
        "train_info": train_info,
        "future_time": None if future_times is None else np.asarray(future_times),
        "future_pred": future_pred,
        "created": datetime.now().strftime("%H:%M:%S"),
    }
