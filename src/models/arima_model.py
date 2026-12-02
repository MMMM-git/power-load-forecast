from .base_model import BaseModel
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA as _ARIMA
import warnings
warnings.filterwarnings("ignore")

class ARIMAModel(BaseModel):
    def adf_test(self, series):
        res = sm.tsa.stattools.adfuller(series)
        return {"ADF统计量":res[0], "p值":res[1], "临界值":res[4]}

    def fit(self, X_train, y_train):
        p = self.params.get("order_p", self.params.get("p", 1))
        d = self.params.get("order_d", self.params.get("d", 1))
        q = self.params.get("order_q", self.params.get("q", 1))
        try:
            self.adf_result = self.adf_test(np.asarray(y_train).ravel())
        except Exception:
            self.adf_result = {}
        self.model = _ARIMA(y_train, order=(p,d,q))
        self.result = self.model.fit()
        self.train_min = y_train.min()
        self.train_max = y_train.max()

    def predict(self, X_test):
        steps = len(X_test)
        pred = self.result.forecast(steps=steps)
        return np.asarray(pred, dtype=float).ravel()
