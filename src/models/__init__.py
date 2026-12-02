from .base_model import BaseModel
from .arima_model import ARIMAModel
from .svm_model import SVMModel
from .lgb_model import LGBModel
from .lstm_model import LSTMModel

MODEL_MAP = {
    "ARIMA": ARIMAModel,
    "SVM": SVMModel,
    "LGBM": LGBModel,
    "LSTM": LSTMModel
}
