import pickle
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
model_path = os.getenv("model_pth")


with open("model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_diabetes(input_data):
    data = pd.DataFrame(input_data, index=[0])
    return model.predict(data)


if __name__ == "__main__":
    input_data = {
        "Pregnancies": 1,
        "Glucose": 85,
        "BloodPressure": 66,
        "SkinThickness": 29,
        "Insulin": 0,
        "BMI": 26.6,
        "DiabetesPedigreeFunction": 0.351,
        "Age": 31,
    }

    pred = predict_diabetes(input_data)

    if pred == 0:
        print("No diabetes")
    else:
        print("Diabetes")
