from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict_diabetes

app = FastAPI(title="diabetes prediction")


class predictionInput(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@app.post("/predict")
def predict(input_data: predictionInput):
    prediction = predict_diabetes(input_data.model_dump())
    return {"prediction": int(prediction[0])}
