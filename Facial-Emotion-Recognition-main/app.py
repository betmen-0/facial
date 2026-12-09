from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from src.predict_utils import load_model, predict_face, CLASS_NAMES

ROOT = Path(__file__).resolve().parent
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

st.set_page_config(page_title="FaceSense AI", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.main {
    background: #0e1117;
}
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}
.hero {
    padding: 2rem;
    border-radius: 15px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    margin-bottom: 2rem;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
}
.hero h1 {
    font-size: 3rem;
    margin: 0;
    font-weight: 700;
}
.hero p {
    font-size: 1.2rem;
    margin: 0.5rem 0 0 0;
    opacity: 0.95;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 2rem;
    background: #1e1e1e;
    padding: 1rem;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    color: #ffffff;
    font-size: 1.1rem;
    font-weight: 500;
    padding: 0.75rem 1.5rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 8px;
}
div[data-testid="stMetricValue"] {
    font-size: 2rem;
    color: #667eea;
}
.stProgress > div > div {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
}
h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
}
p, label, div {
    color: #e0e0e0 !important;
}
.stWarning {
    background: #2d2d2d;
    border-left: 4px solid #ffa726;
    color: #ffa726 !important;
}
.stInfo {
    background: #1a237e;
    border-left: 4px solid #667eea;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🧠 FaceSense AI</h1>
<p>Real-time Facial Expression Recognition | Deep Learning powered</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
except Exception as error:
    st.error(str(error))
    st.stop()

st.write("")
tab1, tab2, tab3 = st.tabs(["Image Analysis", "Camera Snapshot", "About"])

def analyze_image(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    output = rgb.copy()
    results = []

    for (x, y, w, h) in faces:
        label, confidence, probabilities = predict_face(model, gray[y:y+h, x:x+w])
        results.append((label, confidence, probabilities))
        cv2.rectangle(output, (x, y), (x+w, y+h), (20, 190, 110), 2)
        cv2.putText(output, f"{label} {confidence*100:.1f}%",
                    (x, max(y-8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (20, 190, 110), 2)
    return output, results

def show_results(image):
    annotated, results = analyze_image(image)
    left, right = st.columns([1.2, 1])
    with left:
        # Convert numpy array to uint8 and then to PIL Image
        annotated_uint8 = annotated.astype(np.uint8)
        annotated_pil = Image.fromarray(annotated_uint8)
        st.image(annotated_pil, caption="Detected faces and predicted expressions", use_container_width=True)
    with right:
        if not results:
            st.warning("No face detected. Try a clear, front-facing image with good lighting.")
        else:
            st.metric("Faces detected", len(results))
            for i, (label, confidence, probs) in enumerate(results, 1):
                st.subheader(f"Face {i}: {label}")
                st.progress(float(confidence), text=f"Model score: {confidence*100:.1f}%")
                st.caption("Class scores are model outputs, not calibrated probabilities of a person's true feelings.")
                st.bar_chart({name: float(value) for name, value in zip(CLASS_NAMES, probs)})

with tab1:
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    if uploaded:
        show_results(Image.open(uploaded))

with tab2:
    st.info("Take a still image using your device camera. For continuous live webcam detection, run webcam.py.")
    camera_image = st.camera_input("Take a camera snapshot")
    if camera_image:
        show_results(Image.open(camera_image))

with tab3:
    st.subheader("Project overview")
    st.write("""
    FaceSense AI uses a CNN trained on FER-2013 to classify visible facial expressions
    into seven categories. OpenCV detects face regions before classification.
    """)
    st.warning("A facial-expression classifier cannot reliably determine a person's internal emotional state, intent, or mental health.")
    st.write("Model: CNN | Dataset: FER-2013 | Input: 48 × 48 grayscale face images")
