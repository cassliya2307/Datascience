from fastapi import FastAPI
from pydantic import BaseModel

from src.data_ingestion import DataIngestion
from src.data_preprocessing import DataPreprocessing
from src.model import ModelBuilder
from src.model_evaluation import ModelEvaluation
from src.model_tuning import ModelTuning
from src.model_serializer import ModelSerializer
from src.model_deserializer import ModelDeserializer


app = FastAPI()

ingestion = DataIngestion()

data = ingestion.load_data("data/housing.csv")

preprocessing = DataPreprocessing()

X_train, X_test, y_train, y_test, processed = (
    preprocessing.preprocess(data)
)

builder = ModelBuilder()

model = builder.build_model(processed)

tuning = ModelTuning()

best_model = tuning.grid_search(
    model,
    X_train,
    y_train
)

evaluation = ModelEvaluation()

evaluation.evaluate(
    best_model,
    X_train,
    y_train
)

evaluation.test_rmse(
    best_model,
    X_test,
    y_test
)

serializer = ModelSerializer()

serializer.save_model(
    best_model,
    "models/housing_model.pkl"
)

deserializer = ModelDeserializer()

loaded_model = deserializer.load_model(
    "models/housing_model.pkl"
)



class HousingData(BaseModel):

    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: str


@app.get("/health")
def health():

    return {
        "status": "API is running"
    }


@app.post("/predict")
def predict(data: HousingData):

    input_data = [[
        data.longitude,
        data.latitude,
        data.housing_median_age,
        data.total_rooms,
        data.total_bedrooms,
        data.population,
        data.households,
        data.median_income,
        data.ocean_proximity
    ]]

    prediction = loaded_model.predict(input_data)

    return {
        "prediction": prediction.tolist()
    }