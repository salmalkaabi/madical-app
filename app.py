import os, pickle, re
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Nabta Medical AI", page_icon="🩺", layout="wide")

def clean_arabic_text(text):
    text = str(text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_resource
def load_pickle(filename):
    with open(filename, "rb") as file:
        return pickle.load(file)

model = load_pickle("model.pkl")
tfidf = load_pickle("tfidf.pkl")
deep_model = load_pickle("deep_model.pkl") if os.path.exists("deep_model.pkl") else None

st.markdown("""
<style>
.stApp {background:#f5f8fb; color:#172b4d}
.hero {background:linear-gradient(135deg,#123c56,#176b78);border-radius:24px;padding:35px;color:white}
.hero h1 {color:white;font-size:38px}.rtl {direction:rtl;text-align:right}
</style>
<div class="hero"><h1>Arabic Medical Category Predictor</h1>
<div class="rtl">التنبؤ بالفئة الطبية للسؤال العربي</div>
<p>Enter an Arabic medical question and receive an estimated category.</p></div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("arabic_medical_questions.csv", encoding="utf-8")
    df["cleaned_question"] = df["question"].apply(clean_arabic_text)
    return df

st.subheader("Dataset Exploration / استكشاف البيانات")
df = load_data()
top_5 = df["label"].value_counts().nlargest(5)
df_top = df[df["label"].isin(top_5.index)].copy()

# Four charts required by the assignment
c1, c2 = st.columns(2)
with c1:
    st.markdown("**1. Medical categories / الفئات الطبية**")
    st.bar_chart(top_5)
with c2:
    st.markdown("**2. Missing values / القيم الناقصة**")
    st.bar_chart(df[["question", "answer", "label"]].isna().sum())
c3, c4 = st.columns(2)
with c3:
    st.markdown("**3. Question length / طول الأسئلة**")
    lengths = df_top["question"].fillna("").astype(str).str.len()
    st.bar_chart(lengths.value_counts().sort_index().head(30))
with c4:
    st.markdown("**4. Train and test split / تقسيم البيانات**")
    n_train = int(len(df_top) * 0.8)
    st.bar_chart(pd.Series({"Training 80%": n_train, "Testing 20%": len(df_top)-n_train}))

st.subheader("Model comparison / مقارنة النماذج")
if deep_model is not None:
    st.info("Logistic Regression and a neural-network model with two hidden layers are available.")
else:
    st.warning("deep_model.pkl is missing. Run train_models.py before deployment.")

user_input = st.text_area("Medical question / السؤال الطبي",
                          placeholder="مثال: أعاني من صداع مستمر منذ عدة أيام، ما السبب؟")

if st.button("Predict medical category / توقع الفئة الطبية"):
    if not user_input.strip():
        st.warning("Please enter a question / الرجاء إدخال سؤال طبي")
    else:
        cleaned = clean_arabic_text(user_input)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]
        st.success(f"Predicted category / الفئة المتوقعة: {prediction}")
        if hasattr(model, "predict_proba"):
            confidence = float(model.predict_proba(vector).max())
            st.metric("Logistic Regression confidence", f"{confidence:.1%}")
            st.progress(confidence)
        keywords = ["الم", "صداع", "قلب", "حمى", "حراره", "بطن", "سعال",
                    "تعب", "دوخه", "سكري", "تنفس", "ضغط", "غده", "ورم", "جراحه"]
        detected = [word for word in keywords if word in cleaned]
        if detected:
            st.info("Medical keywords / الكلمات الطبية: " + ", ".join(sorted(set(detected))))
        if deep_model is not None:
            deep_prediction = deep_model.predict(vector)[0]
            st.write(f"Neural-network prediction / توقع الشبكة العصبية: **{deep_prediction}**")

st.caption("Educational prototype only. It does not provide medical diagnosis or treatment.")

