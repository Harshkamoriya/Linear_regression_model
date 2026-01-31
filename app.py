

import pickle

import pandas as pd

from fastapi import FastAPI

from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse


app = FastAPI()

with open("model.pkl" , "rb") as f:
    model = pickle.load(f)

with open("features.pkl" , "rb") as f:
    FEATURES = pickle.load(f)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
def frontend():
    with open("static/index.html") as f:
        return f.read()

@app.get("/health")
def health():
    return {"status":"startup profit prediction is live"}

@app.post("/api/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])
        df = pd.get_dummies(df)
        df = df.reindex(columns=FEATURES, fill_value=0)

        prediction = model.predict(df)[0]
        return {"predicted_profit": float(prediction)}

    except Exception as e:
        return {"error": str(e)}


