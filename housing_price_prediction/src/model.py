from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor


class ModelBuilder:

    def build_model(self, processed):

        model = make_pipeline(
            processed,
            RandomForestRegressor(random_state=42)
        )

        return model