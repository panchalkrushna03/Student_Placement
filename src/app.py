from fastapi import FastAPI
import pickle
import numpy as np

# Initialize app
app = FastAPI()

# Load model and scaler
with open(r"D:\Final_ML_Projects\studentperformance\models\model.pkl", "rb") as f:
    model = pickle.load(f)

with open(r"D:\Final_ML_Projects\studentperformance\models\scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# Root endpoint
@app.get("/")
def home():
    return {"message": "ML Model API is running 🚀"}


# Prediction endpoint
@app.post("/predict")
def predict(data: dict):
    try:
        # Convert input data to numpy array
        input_data = np.array(list(data.values())).reshape(1, -1)

        # Scale data
        input_scaled = scaler.transform(input_data)

        # Prediction
        prediction = model.predict(input_scaled)[0]

        return {
            "prediction": int(prediction)
        }
    except Exception as e:
        return {"error": str(e)}