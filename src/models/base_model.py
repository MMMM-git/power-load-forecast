from abc import ABC, abstractmethod
import pandas as pd

class BaseModel(ABC):
    def __init__(self, params: dict):
        self.params = params
        self.model = None
        self.train_min = None
        self.train_max = None

    @abstractmethod
    def fit(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass

    def inverse_transform(self, y):
        if self.train_min is not None and self.train_max is not None:
            return y * (self.train_max - self.train_min) + self.train_min
        return y
