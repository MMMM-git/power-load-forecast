from .base_model import BaseModel
import lightgbm as lgb

class LGBModel(BaseModel):
    def fit(self, X_train, y_train):
        self.model = lgb.LGBMRegressor(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            learning_rate=self.params["learning_rate"],
            random_state=42
        )
        self.model.fit(X_train, y_train)
        self.train_min = y_train.min()
        self.train_max = y_train.max()

    def predict(self, X_test):
        return self.model.predict(X_test)
