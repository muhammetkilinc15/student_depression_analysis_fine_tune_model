"""
FastAPI backend — CIF425 Öğrenci Depresyon Analizi
Swagger UI : http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.models import DepressionRequest, PredictionResponse, HealthResponse
from backend import predictors


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictors.load_model()
    yield


app = FastAPI(
    title="Öğrenci Depresyon Analizi API",
    description="BERTurk tabanlı binary sınıflandırma — Depresyon var / yok.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Sistem"])
def health():
    return HealthResponse(status="ok", model_loaded=predictors.model_loaded)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Tahmin"],
    summary="Öğrenci bilgilerini girerek depresyon riski tahmin et",
)
def predict(req: DepressionRequest):
    if not predictors.model_loaded:
        raise HTTPException(status_code=503, detail="Model yüklü değil.")
    result = predictors.predict(req)
    msg = (
        f"⚠️ Depresyon Riski Yüksek ({result['confidence']*100:.1f}%)"
        if result["label"] == "Depression"
        else f"✅ Depresyon Riski Düşük ({result['confidence']*100:.1f}%)"
    )
    return PredictionResponse(**result, message=msg)
