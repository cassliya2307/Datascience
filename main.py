import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from model import run_pipeline
import pandas as pd

data = pd.read_csv(r"\Users\DELL\Downloads\housing.csv\housing.csv")

X = data.drop(columns='median_house_value')
y = data['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_column = make_pipeline(
    SimpleImputer(strategy='median'),
    # FunctionTransformer(np.log1p),
    StandardScaler()
)

cat_column = make_pipeline(
    OneHotEncoder(handle_unknown='ignore')
)

processed = ColumnTransformer([
    ('num', num_column, make_column_selector(dtype_include=np.number)),
    ('cat', cat_column, make_column_selector(dtype_exclude=np.number))
])

X_train_processed = processed.fit_transform(X_train)

algorithm = {
'linear': LinearRegression(),
'RandomForest': RandomForestRegressor(),
'GradientBoost' :   GradientBoostingRegressor(),
'DecisionTree': DecisionTreeRegressor(),
'SVR': SVR()
}

# results = []
#
#
# for name,algo in algorithm.items():
#     model = make_pipeline(processed, algo)
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_train)
#     cv = -cross_val_score(model, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
#     rmse = root_mean_squared_error(y_train, y_pred)
#     results.append([name, cv, rmse])
# pd.DataFrame(results, columns=['Algorithms', 'RMSE', 'CV']).sort_values('RMSE')

results = []

for name, model in algorithm.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    cv = cross_val_score(model, X, y, cv=5)

    results.append([name, float(rmse), cv.mean()])

df = pd.DataFrame(results, columns=['Algorithms', 'RMSE', 'CV'])

print(df.sort_values('RMSE'))
