import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import  StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR



def split_data(data, target_column, test_size=0.2, random_state=42):

    X = data.drop(columns=target_column)
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def create_preprocessor():
    num_pipeline = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler()
    )
    cat_pipeline = make_pipeline(
        OneHotEncoder(handle_unknown='ignore')
    )
    preprocessor = ColumnTransformer([
        (
            'num',
            num_pipeline,
            make_column_selector(dtype_include=np.number)
        ),
        (
            'cat',
            cat_pipeline,
            make_column_selector(dtype_exclude=np.number)
        )
    ])

    return preprocessor

def create_model():
    preprocessor = create_preprocessor()
    model = make_pipeline(
        preprocessor,
        LinearRegression()
    )
    return model




def train_model(model, X_train, y_train):

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_data, y_data):

    predictions = model.predict(X_data)

    rmse = root_mean_squared_error(
        y_data,
        predictions
    )

    return rmse

def cross_validate_model(model, X_train, y_train, cv=5):

    scores = -cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring='neg_root_mean_squared_error'
    )

    return pd.Series(scores).describe()


def save_model(model, filename='real_estate_model.pkl'):

    joblib.dump(model, filename)

    print(f"Model saved as {filename}")


def run_pipeline(data):
    X_train, X_test, y_train, y_test = split_data(
        data,
        target_column='median_house_value'
    )
    model = create_model()
    trained_model = train_model(
        model,
        X_train,
        y_train
    )
    train_rmse = evaluate_model(
        trained_model,
        X_train,
        y_train
    )
    test_rmse = evaluate_model(
        trained_model,
        X_test,
        y_test
    )
    cv_results = cross_validate_model(
        trained_model,
        X_train,
        y_train
    )
    save_model(trained_model)
    print("Training RMSE:", train_rmse)
    print("Testing RMSE:", test_rmse)
    print("\nCross Validation Results")
    print(cv_results)

    return trained_model


# =========================
# ▶️ Run Everything
# =========================
# Example:
# data = pd.read_csv("housing.csv")
# model = run_pipeline(data)