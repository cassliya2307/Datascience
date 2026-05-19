#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import joblib
#%%
data = pd.read_csv(r"\Users\DELL\Downloads\housing.csv\housing.csv")
#%%
data['room_per_household'] = data['total_rooms'] / data['households']
data['bedroom_per_household'] = data['total_bedrooms'] / data['households']
data['person_per_household'] = data['population'] / data['households']
data['person_per_bedroom'] = data['population'] / data['total_bedrooms']

#%%
X = data.drop(columns='median_house_value')
y = data['median_house_value']
#%%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#%%
num_column = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler()
)

cat_column = make_pipeline(
    OneHotEncoder(handle_unknown='ignore')
)

processed = ColumnTransformer([
    ('num', num_column, make_column_selector(dtype_include=np.number)),
    ('cat', cat_column, make_column_selector(dtype_exclude=np.number))
])
#%%
X_trained_process = processed.fit_transform(X_test)
#%%
param_distributions = {
    'randomforestregressor__max_depth': [3, 5, 8],
    'randomforestregressor__min_samples_split' : [10, 20, 50],
    'randomforestregressor__min_samples_leaf': [5, 10, 20],
    'randomforestregressor__max_features' : ['sqrt', 'log2'],
    'randomforestregressor__n_estimators' : [50, 100, 150]
}
#%%
random_forest = make_pipeline(processed, RandomForestRegressor(random_state=42))
random_search = RandomizedSearchCV(random_forest, param_distributions=param_distributions, cv=5, n_iter=10, scoring='neg_root_mean_squared_error', random_state=42)
random_search.fit(X_train, y_train)

#%%
print(f'The best params: {random_search.best_params_}')
print(f'The best score: {random_search.best_score_}')
#%%
params = {
    'randomforestregressor__n_estimators': [80, 100, 120],
    'randomforestregressor__min_samples_split': [8, 10, 12],
    'randomforestregressor__min_samples_leaf':  [3, 5, 7],
    'randomforestregressor__max_features': ['sqrt'],
    'randomforestregressor__max_depth': [6, 8, 10]
}
#%%
grid_search = GridSearchCV(random_forest, params, cv=5, scoring='neg_root_mean_squared_error')
grid_search.fit(X_train, y_train)
#%%
print(f'The best params: {grid_search.best_params_}')
print(f'The best score: {grid_search.best_score_}')
#%%
model = grid_search.best_estimator_
final_pred = model.predict(X_test)
model_rmse = root_mean_squared_error(y_test, final_pred)
model_rmse