import streamlit as st
import pickle
import re
import arabic_reshaper
from bidi.algorithm import get_display

# Set page configuration
st.set_page_config(page_title="Arabic Medical Classifier", layout="centered")

# Helper function to reshape Arabic text for correct rendering
def fix_arabic_text(text):
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)

# Preprocessing function
def clean_arabic_text(text):
    text = str(text)
    # Remove diacritics (Tashkeel)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Normalize Alef
    text = re.sub('[إأآا]', 'ا', text)
    # Normalize Taa Marbuta and Yaa
    text = re.sub('ة', 'ه', text)
    text = re.sub('ى', 'ي', text)
    # Keep only Arabic letters and spaces
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load the models and vectorizer
@st.cache_resource
def load_resources():
    try:
        with open("model.pkl", "rb") as f:
            lr_model = pickle.load(f)
        with open("deep_model.pkl", "rb") as f:
            dl_model = pickle.load(f)
        with open("tfidf.pkl", "rb") as f:
            tfidf_vectorizer = pickle.load(f)
        return lr_model, dl_model, tfidf_vectorizer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

lr_model, dl_model, tfidf = load_resources()

# App UI
st.title("🩺 تصنيف الأسئلة الطبية باللغة العربية")
st.write("قم بكتابة سؤالك الطبي باللغة العربية لتحديد القسم الطبي المناسب له.")

# Question Input
user_input = st.text_area("اكتب سؤالك هنا:", height=150)

# Model Selection
model_choice = st.selectbox(
    "اختر نموذج التصنيف:",
    ["Logistic Regression (أعلى دقة)", "Deep Learning Neural Network (MLP)"]
)

if st.button("تصنيف السؤال"):
    if user_input.strip() == "":
        st.warning("الرجاء إدخال سؤال طبي للبدء.")
    elif lr_model is None or dl_model is None or tfidf is None:
        st.error("فشل تحميل النماذج. تأكد من وجود ملفات الـ pkl في نفس المسار.")
    else:
        # Preprocess input
        cleaned_text = clean_arabic_text(user_input)
        
        # Vectorize input
        vectorized_text = tfidf.transform([cleaned_text])
        
        # Predict
        if "Logistic Regression" in model_choice:
            prediction = lr_model.predict(vectorized_text)[0]
        else:
            # Deep model prediction needs decoding if it was encoded with LabelEncoder
            # We can map predicted class index if deep_model predicts integers
            pred_index = dl_model.predict(vectorized_text)[0]
            # Logistic Regression classes can serve as original labels lookup
            prediction = lr_model.classes_[pred_index] if hasattr(lr_model, 'classes_') else f"Category ID: {pred_index}"
        
        # Display result
        st.success("🎉 تم التصنيف بنجاح!")
        st.write(f"**القسم الطبي المتوقع:** {prediction}")
