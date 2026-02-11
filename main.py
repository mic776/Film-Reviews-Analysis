from typing import List
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

MODEL_PATH = "model.pkl"

app = FastAPI(title="Reviews Sentiment API")


class PredictRequest(BaseModel):
    reviews: List[str] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    predictions: List[str]


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Train with model_train.py first."
        ) from exc


model = load_model()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if not payload.reviews:
        raise HTTPException(status_code=400, detail="reviews must be a non-empty list")
    try:
        preds = model.predict(payload.reviews)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse(predictions=[str(p) for p in preds])

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
