"""
ASD Screening - Simple Web App (Streamlit)
--------------------------------------------
Loads the trained model + encoders and lets the user fill a small form
to get a prediction: ASD (Yes) or No ASD.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ASD Screening Predictor", page_icon="🧩", layout="centered")

# ---------------------------------------------------------------------------
# Load model + encoders (cached so it only loads once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    encoders = joblib.load("encoders.pkl")
    return model, encoders


model, encoders = load_artifacts()

st.title("🧩 ASD Screening Predictor")
st.write(
    "أداة بسيطة تتنبأ باحتمالية الإصابة بالتوحد (ASD) بناءً على أسئلة الفحص السلوكي. "
    "دي أداة تعليمية / تجريبية فقط ومش بديل عن التشخيص الطبي."
)

st.divider()

# ---------------------------------------------------------------------------
# A1 - A10 behavioral screening questions (Yes/No -> 1/0)
# ---------------------------------------------------------------------------
st.subheader("1) أسئلة الفحص السلوكي (A1-A10)")

questions = [
    "A1: هل تلاحظ/ي أن الشخص ينتبه لأصوات صغيرة قد لا يلاحظها الآخرون؟",
    "A2: هل يركز الشخص عادة على التفاصيل الصغيرة أكثر من الصورة العامة؟",
    "A3: هل يجد الشخص صعوبة في عمل أكثر من شيء واحد في نفس الوقت؟",
    "A4: هل يجد الشخص صعوبة في العودة لما كان يفعله بعد انقطاعه؟",
    "A5: هل يجد الشخص صعوبة في فهم النوايا/المشاعر من نبرة الصوت؟",
    "A6: هل يجد الشخص صعوبة في معرفة نوايا الآخرين؟",
    "A7: هل يجد الشخص صعوبة في التفاعل الاجتماعي البسيط (small talk)؟",
    "A8: هل يجد الشخص صعوبة في تخيل نفسه مكان شخصية في قصة؟",
    "A9: هل يفضل الشخص الأنشطة الفردية أكثر من الجماعية؟",
    "A10: هل يجد الشخص صعوبة في تكوين صداقات جديدة؟",
]

a_scores = []
for i, q in enumerate(questions, start=1):
    ans = st.radio(q, options=["لا", "نعم"], horizontal=True, key=f"a{i}")
    a_scores.append(1 if ans == "نعم" else 0)

st.divider()

# ---------------------------------------------------------------------------
# Demographic / background info
# ---------------------------------------------------------------------------
st.subheader("2) بيانات عامة")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("العمر", min_value=1, max_value=120, value=25, step=1)
    gender = st.selectbox("النوع", options=list(encoders["gender"].classes_))
    ethnicity = st.selectbox("العرق (Ethnicity)", options=list(encoders["ethnicity"].classes_))
    jaundice = st.selectbox("هل أصيب بيرقان عند الولادة؟", options=list(encoders["jaundice"].classes_))

with col2:
    austim = st.selectbox("هل يوجد تاريخ عائلي للتوحد؟", options=list(encoders["austim"].classes_))
    country = st.selectbox("بلد الإقامة", options=list(encoders["contry_of_res"].classes_))
    used_app_before = st.selectbox(
        "هل استخدم هذا الاختبار من قبل؟", options=list(encoders["used_app_before"].classes_)
    )
    relation = st.selectbox("مين اللي بيملأ الاستمارة؟", options=list(encoders["relation"].classes_))

result_score = st.number_input(
    "Result score (مجموع درجة الفحص، لو معروف - وإلا اتركها كما هي)",
    min_value=0.0,
    max_value=20.0,
    value=float(sum(a_scores)),
    step=0.1,
)

st.divider()

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
if st.button("🔍 توقع النتيجة", type="primary", use_container_width=True):
    row = {
        "A1_Score": a_scores[0],
        "A2_Score": a_scores[1],
        "A3_Score": a_scores[2],
        "A4_Score": a_scores[3],
        "A5_Score": a_scores[4],
        "A6_Score": a_scores[5],
        "A7_Score": a_scores[6],
        "A8_Score": a_scores[7],
        "A9_Score": a_scores[8],
        "A10_Score": a_scores[9],
        "age": age,
        "gender": encoders["gender"].transform([gender])[0],
        "ethnicity": encoders["ethnicity"].transform([ethnicity])[0],
        "jaundice": encoders["jaundice"].transform([jaundice])[0],
        "austim": encoders["austim"].transform([austim])[0],
        "contry_of_res": encoders["contry_of_res"].transform([country])[0],
        "used_app_before": encoders["used_app_before"].transform([used_app_before])[0],
        "result": result_score,
        "relation": encoders["relation"].transform([relation])[0],
    }

    # keep the exact same column order the model was trained on
    input_df = pd.DataFrame([row])[
        [
            "A1_Score", "A2_Score", "A3_Score", "A4_Score", "A5_Score",
            "A6_Score", "A7_Score", "A8_Score", "A9_Score", "A10_Score",
            "age", "gender", "ethnicity", "jaundice", "austim",
            "contry_of_res", "used_app_before", "result", "relation",
        ]
    ]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ النتيجة: احتمالية وجود ASD (نسبة الثقة: {probability:.0%})")
    else:
        st.success(f"✅ النتيجة: لا يوجد مؤشر على ASD (نسبة الثقة: {(1 - probability):.0%})")

    st.caption(
        "تنويه: النتيجة دي من نموذج تعلم آلي تدرب على بيانات محدودة، ومش تشخيص طبي. "
        "استشر متخصص لو محتاج تقييم فعلي."
    )
