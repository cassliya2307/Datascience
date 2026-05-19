from sklearn.model_selection import (
    RandomizedSearchCV,
    GridSearchCV
)


class ModelTuning:

    def random_search(
        self,
        model,
        X_train,
        y_train
    ):

        param_distributions = {
            'randomforestregressor__max_depth': [3, 5, 8],
            'randomforestregressor__min_samples_split': [10, 20, 50],
            'randomforestregressor__min_samples_leaf': [5, 10, 20],
            'randomforestregressor__max_features': ['sqrt', 'log2'],
            'randomforestregressor__n_estimators': [50, 100, 150]
        }

        random_search = RandomizedSearchCV(
            model,
            param_distributions=param_distributions,
            cv=5,
            n_iter=10,
            scoring='neg_root_mean_squared_error',
            random_state=42
        )

        random_search.fit(X_train, y_train)

        print(random_search.best_params_)
        print(random_search.best_score_)

        return random_search.best_estimator_

    def grid_search(
        self,
        model,
        X_train,
        y_train
    ):

        params = {
            'randomforestregressor__n_estimators': [80, 100, 120],
            'randomforestregressor__min_samples_split': [8, 10, 12],
            'randomforestregressor__min_samples_leaf': [3, 5, 7],
            'randomforestregressor__max_features': ['sqrt'],
            'randomforestregressor__max_depth': [6, 8, 10]
        }

        grid_search = GridSearchCV(
            model,
            params,
            cv=5,
            scoring='neg_root_mean_squared_error'
        )

        grid_search.fit(X_train, y_train)

        print(grid_search.best_params_)
        print(grid_search.best_score_)

        return grid_search.best_estimator_