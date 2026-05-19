import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split


class DataPreprocessing:

    def preprocess(self, data):
        data['room_per_household'] = (
            data['total_rooms'] / data['households']
        )

        data['bedroom_per_household'] = (
            data['total_bedrooms'] / data['households']
        )

        data['person_per_household'] = (
            data['population'] / data['households']
        )

        data['person_per_bedroom'] = (
            data['population'] / data['total_bedrooms']
        )

        X = data.drop(columns='median_house_value')
        y = data['median_house_value']

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
        num_column = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler()
        )

        cat_column = make_pipeline(
            OneHotEncoder(handle_unknown='ignore')
        )

        processed = ColumnTransformer([
            (
                'num',
                num_column,
                make_column_selector(dtype_include=np.number)
            ),
            (
                'cat',
                cat_column,
                make_column_selector(dtype_exclude=np.number)
            )
        ])

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            processed
        )