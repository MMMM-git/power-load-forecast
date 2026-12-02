from .base_model import BaseModel
from sklearn.svm import SVR

class SVMModel(BaseModel):
    def fit(self, X_train, y_train):
        self.model = SVR(
            C=self.params["C"],
            gamma=self.params["gamma"],
            kernel=self.params["kernel"]
        )
        self.model.fit(X_train, y_train)
        self.train_min = y_train.min()
        self.train_max = y_train.max()

    def predict(self, X_test):
        return self.model.predict(X_test)
