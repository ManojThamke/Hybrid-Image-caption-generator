import streamlit as st
import os
import sys
import pickle
import numpy as np
from PIL import Image
import time

# --------------------------------------------
# ADD PROJECT ROOT TO PATH
# --------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# --------------------------------------------
# IMPORTS
# --------------------------------------------
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

# Custom Project Modules
from src.model import build_model
from src.blip_caption import generate_blip_caption
from src.gemini_refiner import improve_caption
from src.vision_detector import detect_objects  # <--- Google Vision Integration

# --------------------------------------------
# PATHS & CONSTANTS
# --------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "models", "coco_caption_model.h5")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer", "tokenizer_coco.pkl")
IMAGE_SIZE = 224
MAX_CAPTION_LENGTH = 51

# --------------------------------------------
# PAGE CONFIG
# --------------------------------------------
st.set_page_config(
    page_title="NeuroCaption AI | MU Elite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------
# HYPER-ANIMATED CSS
# --------------------------------------------
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
<style>
    .stApp { background: #05070a; color: #e1e1e1; }
    @keyframes slideUp { from { opacity: 0; transform: translateY(40px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes pulseGlow { 0% { box-shadow: 0 0 10px #00d2ff; } 50% { box-shadow: 0 0 25px #00d2ff; } 100% { box-shadow: 0 0 10px #00d2ff; } }
    
    .main-header {
        background: linear-gradient(90deg, #00d2ff, #3a7bd5, #00ff88);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900; font-size: 4rem !important;
        text-align: center; margin-bottom: 0px;
        animation: slideUp 0.8s ease-out;
    }

    .img-container {
        border-radius: 20px; overflow: hidden;
        border: 2px solid rgba(0, 210, 255, 0.3);
        transition: all 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        animation: slideUp 1s ease-out;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 24px; padding: 25px;
        margin-bottom: 20px; animation: slideUp 1.2s ease-out;
    }

    .final-box {
        background: rgba(0, 210, 255, 0.05);
        border: 1px solid #00ff88;
        padding: 25px; border-radius: 15px;
        font-size: 1.5rem; font-weight: 600;
        animation: pulseGlow 2s infinite ease-in-out;
    }

    .status-badge {
        font-size: 0.7rem; font-weight: 800; color: #00d2ff;
        background: rgba(0, 210, 255, 0.1);
        padding: 4px 12px; border-radius: 50px;
        text-transform: uppercase; letter-spacing: 2px;
        margin-bottom: 8px; display: inline-block;
    }

    div.stButton > button {
        background: linear-gradient(45deg, #00d2ff, #3a7bd5) !important;
        border: none !important; color: white !important;
        font-weight: 800 !important; border-radius: 12px !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------
# LOAD RESOURCES
# --------------------------------------------
@st.cache_resource
def load_resources():
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    model = build_model()
    model.load_weights(MODEL_PATH)
    cnn = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    return model, tokenizer, cnn

model, tokenizer, cnn_model = load_resources()

# --------------------------------------------
# CORE LOGIC FUNCTIONS
# --------------------------------------------
def extract_feature(image):
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    feature = cnn_model.predict(image, verbose=0)
    return feature.flatten()

def generate_caption(feature, temperature=1.0):
    start = tokenizer.word_index["<start>"]
    sequence = [start]
    caption = []
    for _ in range(MAX_CAPTION_LENGTH):
        padded = pad_sequences([sequence], maxlen=MAX_CAPTION_LENGTH)
        preds = model.predict([feature.reshape(1, -1), padded], verbose=0)[0]
        preds = np.log(preds + 1e-10) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))
        word_id = np.random.choice(len(preds), p=preds)
        word = tokenizer.index_word.get(word_id)
        if word is None or word == "<end>": break
        caption.append(word)
        sequence.append(word_id)
        if len(caption) >= 12: break
    return " ".join(caption)

def generate_multiple_captions(feature, count, temp):
    captions = set()
    while len(captions) < count:
        captions.add(generate_caption(feature, temp))
    return list(captions)

# --------------------------------------------
# SIDEBAR
# --------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='text-align:center;'>🚀 ENGINE</h2>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("📥 Upload Image Data", type=["jpg", "jpeg", "png"])
    st.divider()
    caption_count = st.slider("Neural Samples", 1, 5, 3)
    creativity = st.slider("Temperature", 0.5, 2.0, 1.2)
    st.divider()
    show_baseline = st.toggle("🛰 Show Raw Seeds", value=False)
    use_ai_refine = st.toggle("🧠 AI Fusion (Gemini)", value=True)
    st.divider()
    st.caption("NeuroCaption MU Final v7.5")

# --------------------------------------------
# MAIN UI
# --------------------------------------------
st.markdown("<h1 class='main-header'>NEUROCAPTION AI</h1>", unsafe_allow_html=True)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.markdown("<span class='status-badge'>Visual Stream</span>", unsafe_allow_html=True)
        st.markdown("<div class='img-container'>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        if st.button("⚡ EXECUTE MULTIMODAL SYNTHESIS"):
            prog_container = st.container()
            with prog_container:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Logic Scoping
                objects = []
                blip_caption = ""
                model_captions = []
                final_caption = ""

                # --- PIPELINE STAGES ---
                # Stage 1: CNN Feature Extraction
                status_text.markdown("**Current Task:** `🧱 Feature Extraction (CNN)`")
                feature = extract_feature(image)
                progress_bar.progress(25)
                time.sleep(0.3)

                # Stage 2: BLIP + Google Vision Integration
                status_text.markdown("**Current Task:** `🌐 Context & Object Detection (Google Vision)`")
                blip_caption = generate_blip_caption(image)
                image_bytes = uploaded_file.getvalue()
                try:
                    objects = detect_objects(image_bytes)
                except Exception as e:
                    objects = ["Detection Unavailable"]
                progress_bar.progress(50)
                time.sleep(0.3)

                # Stage 3: LSTM Caption Generation
                status_text.markdown("**Current Task:** `🧬 Sequence Sampling (LSTM)`")
                model_captions = generate_multiple_captions(feature, caption_count, creativity)
                progress_bar.progress(75)
                time.sleep(0.3)

                # Stage 4: Gemini Refinement
                status_text.markdown("**Current Task:** `✨ Synergy Synthesis (Gemini)`")
                if use_ai_refine:
                    try:
                        # Multimodal prompt combining all streams
                        combined_input = f"""
                        Detected Tags: {', '.join(objects)}
                        LSTM Variation Seeds: {model_captions}
                        Baseline Context: {blip_caption}
                        """
                        final_caption = improve_caption(combined_input)
                    except:
                        final_caption = "Refinement Connectivity Error."
                progress_bar.progress(100)
                
                time.sleep(0.5)
                status_text.empty()
                progress_bar.empty()

            # --- DISPLAY RESULTS ---
            if use_ai_refine and final_caption:
                st.markdown("<span class='status-badge' style='color:#00ff88;'>Final AI Synthesis</span>", unsafe_allow_html=True)
                st.markdown(f"<div class='final-box'>{final_caption}</div>", unsafe_allow_html=True)
                st.write("")

            # Descriptor Section
            st.markdown("<span class='status-badge'>Primary Descriptor (BLIP)</span>", unsafe_allow_html=True)
            st.markdown(f"<div class='glass-card' style='font-size:1.1rem; border-left: 4px solid #00d2ff;'>{blip_caption.capitalize()}</div>", unsafe_allow_html=True)

            # Object Detection Chips
            st.markdown("<span class='status-badge'>Detected Objects (Google Vision)</span>", unsafe_allow_html=True)
            obj_html = "<div class='glass-card' style='padding:15px; display:flex; flex-wrap:wrap; gap:10px;'>"
            for obj in objects[:8]:
                obj_html += f"<span style='background:rgba(0,210,255,0.1); padding:5px 12px; border-radius:15px; font-size:0.85rem; border:1px solid rgba(0,210,255,0.2);'>#{obj}</span>"
            obj_html += "</div>"
            st.markdown(obj_html, unsafe_allow_html=True)

            # Baseline Seeds (Optional Toggle)
            if show_baseline:
                st.markdown("<span class='status-badge' style='opacity:0.6;'>System Seeds (LSTM)</span>", unsafe_allow_html=True)
                for cap in model_captions:
                    st.markdown(f"<div style='background:rgba(255,255,255,0.03); padding:8px 15px; border-radius:12px; margin-bottom:8px; border:1px solid rgba(255,255,255,0.05); font-size:0.8rem;'>• {cap.capitalize()}</div>", unsafe_allow_html=True)
            
            st.snow()
else:
    st.markdown("<div style='text-align:center; padding: 120px 0;'><h2 style='opacity: 0.5;'>Ready for Visual Data Pulse...</h2></div>", unsafe_allow_html=True)

# --------------------------------------------
# FOOTER
# --------------------------------------------
st.divider()
f1, f2, f3, f4 = st.columns(4)
with f1: st.markdown("<div style='text-align:center; opacity:0.4;'><b>ENC</b><br>ResNet50</div>", unsafe_allow_html=True)
with f2: st.markdown("<div style='text-align:center; opacity:0.4;'><b>DET</b><br>Google Vision</div>", unsafe_allow_html=True)
with f3: st.markdown("<div style='text-align:center; opacity:0.4;'><b>DEC</b><br>Stacked LSTM</div>", unsafe_allow_html=True)
with f4: st.markdown("<div style='text-align:center; opacity:0.4;'><b>REF</b><br>Gemini Pro</div>", unsafe_allow_html=True)