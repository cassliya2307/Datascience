from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


class ModelEvaluation:

    def evaluate(self, model, X_train, y_train):

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring='neg_root_mean_squared_error'
        )

        rmse_scores = -scores

        print("Cross Validation RMSE:")
        print(rmse_scores.mean())

    def test_rmse(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        rmse = root_mean_squared_error(
            y_test,
            predictions
        )

        print("Test RMSE:", rmse)