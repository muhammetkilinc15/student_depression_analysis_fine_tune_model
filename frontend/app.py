"""
Gradio frontend — CIF425 Öğrenci Depresyon Analizi
Backend ayrı terminalde çalışmalı: uvicorn backend.main:app --reload
"""

import requests
import gradio as gr

API_URL = "http://localhost:8000/predict"


def predict(gender, age, degree, academic_pressure, cgpa,
            study_satisfaction, sleep_duration, dietary_habits,
            work_hours, financial_stress, suicidal_thoughts, family_history):
    payload = {
        "gender": gender,
        "age": int(age),
        "degree": degree,
        "academic_pressure": academic_pressure,
        "cgpa": cgpa,
        "study_satisfaction": study_satisfaction,
        "sleep_duration": sleep_duration,
        "dietary_habits": dietary_habits,
        "work_hours": work_hours,
        "financial_stress": financial_stress,
        "suicidal_thoughts": suicidal_thoughts,
        "family_history": family_history,
    }
    try:
        r = requests.post(API_URL, json=payload, timeout=30)
        if r.status_code == 503:
            return r.json().get("detail", "Model yüklü değil."), {}
        r.raise_for_status()
        data = r.json()
        tr_map = {"Depression": "Depresyon Var", "No Depression": "Depresyon Yok"}
        scores_tr = {tr_map.get(k, k): v for k, v in data["scores"].items()}
        return data["message"], scores_tr
    except requests.ConnectionError:
        return "Backend'e bağlanılamadı. `uvicorn backend.main:app --reload` çalışıyor mu?", {}
    except Exception as e:
        return f"Hata: {e}", {}


with gr.Blocks(title="Öğrenci Depresyon Analizi") as demo:
    gr.Markdown("# Öğrenci Depresyon Analizi")
    gr.Markdown("BERTurk tabanlı model. Öğrenci bilgilerini girerek depresyon riskini tahmin edin.")

    with gr.Row():
        with gr.Column():
            gender = gr.Radio(
                ["Male", "Female"], label="Cinsiyet", value="Male",
                info="Erkek / Kadın"
            )
            age    = gr.Slider(16, 40, value=22, step=1, label="Yaş")
            degree = gr.Dropdown(
                choices=[
                    ("Lise (12. Sınıf)",          "Class 12"),
                    ("Ticaret Lisansı (B.Com)",    "B.Com"),
                    ("Eğitim Lisansı (B.Ed)",      "B.Ed"),
                    ("Eczacılık Lisansı (B.Pharm)","B.Pharm"),
                    ("Teknoloji Lisansı (B.Tech)", "B.Tech"),
                    ("Beşeri Bilimler (BA)",       "BA"),
                    ("Bilgisayar Uygulamaları (BCA)", "BCA"),
                    ("Mühendislik (BE)",            "BE"),
                    ("Otelcilik Yönetimi (BHM)",   "BHM"),
                    ("Fen Bilimleri Lisans (BSc)", "BSc"),
                    ("Hukuk (LLB)",                "LLB"),
                    ("Yüksek Lisans - Beşeri (MA)","MA"),
                    ("İşletme Yüksek Lisans (MBA)","MBA"),
                    ("Bilgisayar Uygulamaları YL (MCA)", "MCA"),
                    ("Tıp Doktorası (MD)",         "MD"),
                    ("Eğitim Yüksek Lisans (M.Ed)","M.Ed"),
                    ("Eczacılık YL (M.Pharm)",     "M.Pharm"),
                    ("Teknoloji YL (M.Tech)",      "M.Tech"),
                    ("Fen Bilimleri YL (MSc)",     "MSc"),
                    ("Doktora (PhD)",               "PhD"),
                ],
                label="Eğitim Seviyesi", value="BSc",
            )
            academic_pressure  = gr.Slider(0.0, 1.0, value=0.6, step=0.2, label="Akademik Baskı",
                                           info="0 = Çok düşük  →  1 = Çok yüksek")
            cgpa               = gr.Slider(0.0, 1.0, value=0.75, step=0.01, label="CGPA (normalize)",
                                           info="0 = Düşük  →  1 = Yüksek")
            study_satisfaction = gr.Slider(0.0, 1.0, value=0.6, step=0.2, label="Çalışma Memnuniyeti",
                                           info="0 = Çok düşük  →  1 = Çok yüksek")

        with gr.Column():
            sleep_duration = gr.Dropdown(
                ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"],
                label="Uyku Süresi", value="7-8 hours",
                info="5 saatten az / 5-6 saat / 7-8 saat / 8 saatten fazla",
            )
            dietary_habits    = gr.Radio(
                ["Healthy", "Moderate", "Unhealthy"], label="Beslenme Alışkanlığı", value="Moderate",
                info="Sağlıklı / Orta / Sağlıksız"
            )
            work_hours        = gr.Slider(0.0, 1.0, value=0.5, step=0.083, label="Günlük Çalışma/Ders Saati",
                                          info="0 = Az  →  1 = Çok")
            financial_stress  = gr.Slider(0.0, 1.0, value=0.25, step=0.25, label="Finansal Stres",
                                          info="0 = Yok  →  1 = Çok yüksek")
            suicidal_thoughts = gr.Radio(
                ["Yes", "No"], label="Geçmişte İntihar Düşüncesi", value="No",
                info="Evet / Hayır"
            )
            family_history    = gr.Radio(
                ["Yes", "No"], label="Ailede Ruhsal Hastalık Geçmişi", value="No",
                info="Evet / Hayır"
            )

    btn = gr.Button("Analiz Et", variant="primary", size="lg")

    with gr.Row():
        result_text   = gr.Textbox(label="Sonuç")
        result_scores = gr.JSON(label="Skor Dağılımı")

    btn.click(
        predict,
        inputs=[gender, age, degree, academic_pressure, cgpa,
                study_satisfaction, sleep_duration, dietary_habits,
                work_hours, financial_stress, suicidal_thoughts, family_history],
        outputs=[result_text, result_scores],
    )

    gr.Examples(
        examples=[
            ["Female", 20, "Class 12", 1.0, 0.72, 0.4, "Less than 5 hours", "Unhealthy", 0.333, 1.0, "Yes", "Yes"],
            ["Male",   25, "BSc",      0.4, 0.86, 0.8, "7-8 hours",         "Healthy",   0.25,  0.0, "No",  "No"],
            ["Male",   28, "M.Tech",   0.6, 0.95, 0.6, "7-8 hours",         "Moderate",  0.833, 0.25, "Yes", "Yes"],
        ],
        inputs=[gender, age, degree, academic_pressure, cgpa,
                study_satisfaction, sleep_duration, dietary_habits,
                work_hours, financial_stress, suicidal_thoughts, family_history],
        label="Örnek Öğrenciler",
    )

if __name__ == "__main__":
    demo.launch()
