from fastapi import FastAPI
from pydantic import BaseModel
import mlflow
import pandas as pd
import os

# 1. Initialize our Web App
app = FastAPI(title="Fraud Detection API")

# 2. The "Bloodhound" Search: Find the exact folder containing the model
print("Locating the saved model...")
MODEL_URI = None
# This will search every folder inside mlruns until it finds the MLmodel file
for root, dirs, files in os.walk("mlruns"):
    if "MLmodel" in files:
        MODEL_URI = root
        break

if MODEL_URI is None:
    raise RuntimeError("Could not find the model inside the mlruns folder!")

print(f"Loading model directly from: {MODEL_URI}")
model = mlflow.pyfunc.load_model(MODEL_URI)

# 3. Define what an incoming transaction looks like
class Transaction(BaseModel):
    features: list[float]

# 4. Create the "Predict" endpoint
@app.post("/predict")
def predict_fraud(transaction: Transaction):
    column_names = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10', 
                    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 
                    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']
    
    data = pd.DataFrame([transaction.features], columns=column_names)
    prediction = model.predict(data)[0]
    
    result = "Fraud" if prediction == 1 else "Normal"
    return {"prediction": result, "status": 200}

# 5. Create a simple health check endpoint
@app.get("/")
def health_check():
    return {"message": "Fraud Detection API is running flawlessly in Docker!"}