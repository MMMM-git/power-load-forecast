import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)
    # 过滤掉真值为0的样本，防止MAPE爆炸
    mask = y_true != 0
    yt_valid = y_true[mask]
    yp_valid = y_pred[mask]

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    if len(yt_valid) > 0:
        mape = np.mean(np.abs((yt_valid - yp_valid) / yt_valid)) * 100
    else:
        mape = np.nan
    return {
        "MAE": round(mae,4),
        "MSE": round(mse,4),
        "RMSE": round(rmse,4),
        "MAPE(%)": round(mape,2) if not np.isnan(mape) else np.nan,
        "R2": round(r2,4)
    }
