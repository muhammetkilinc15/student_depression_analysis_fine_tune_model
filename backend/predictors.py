import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "depression_model")

_tokenizer = None
_model = None
_device = None
model_loaded = False


def load_model():
    global _tokenizer, _model, _device, model_loaded
    if not os.path.isdir(MODEL_DIR):
        print(f"[WARN] Model dizini bulunamadı: {MODEL_DIR}")
        return
    try:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(_device)
        model_loaded = True
        print(f"[OK] Model yüklendi ({_device}): {MODEL_DIR}")
    except Exception as e:
        print(f"[WARN] Model yüklenemedi: {e}")


def _pressure_label(val: float) -> str:
    if val <= 0.2:   return "very low"
    elif val <= 0.4: return "low"
    elif val <= 0.6: return "moderate"
    elif val <= 0.8: return "high"
    else:            return "very high"


def predict(req) -> dict:
    text = (
        f"Gender: {req.gender}. "
        f"Age: {req.age}. "
        f"Degree: {req.degree}. "
        f"Academic pressure: {_pressure_label(req.academic_pressure)}. "
        f"CGPA: {req.cgpa:.2f}. "
        f"Study satisfaction: {_pressure_label(req.study_satisfaction)}. "
        f"Sleep duration: {req.sleep_duration}. "
        f"Dietary habits: {req.dietary_habits}. "
        f"Work/study hours: {_pressure_label(req.work_hours)}. "
        f"Financial stress: {_pressure_label(req.financial_stress)}. "
        f"Suicidal thoughts: {req.suicidal_thoughts}. "
        f"Family history of mental illness: {req.family_history}."
    )
    inputs = _tokenizer(text, truncation=True, max_length=128, return_tensors="pt").to(_device)
    with torch.no_grad():
        logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().tolist()
    label_id = int(torch.argmax(logits, dim=-1))
    label = _model.config.id2label[label_id]
    scores = {_model.config.id2label[i]: round(p, 4) for i, p in enumerate(probs)}
    return {"label": label, "confidence": round(probs[label_id], 4), "scores": scores}
