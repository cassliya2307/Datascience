import joblib


class ModelDeserializer:

    def load_model(self, path):

        model = joblib.load(path)

        return model