import joblib


class ModelSerializer:

    def save_model(self, model, path):

        joblib.dump(model, path)

        print("Model saved successfully")