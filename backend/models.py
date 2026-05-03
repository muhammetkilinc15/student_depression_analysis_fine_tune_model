from pydantic import BaseModel, Field
from typing import Optional


class DepressionRequest(BaseModel):
    gender: str = Field(..., examples=["Male"])
    age: int = Field(..., ge=16, le=40, examples=[22])
    degree: str = Field(..., examples=["BSc"])
    academic_pressure: float = Field(..., ge=0.0, le=1.0, examples=[0.6])
    cgpa: float = Field(..., ge=0.0, le=1.0, examples=[0.75])
    study_satisfaction: float = Field(..., ge=0.0, le=1.0, examples=[0.6])
    sleep_duration: str = Field(..., examples=["7-8 hours"])
    dietary_habits: str = Field(..., examples=["Moderate"])
    work_hours: float = Field(..., ge=0.0, le=1.0, examples=[0.5])
    financial_stress: float = Field(..., ge=0.0, le=1.0, examples=[0.25])
    suicidal_thoughts: str = Field(..., examples=["No"])
    family_history: str = Field(..., examples=["No"])


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
