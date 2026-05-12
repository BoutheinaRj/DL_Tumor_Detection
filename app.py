import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from tensorflow.keras.models import load_model
import base64

# Charger les variables d'environnement
load_dotenv()

# Configuration
BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = int(os.getenv("IMG_SIZE", 128))

# Chemins des modèles
BRAIN_MODEL_PATH = BASE_DIR / os.getenv("MODEL_PATH_BRAIN", "models/final_finetuned_all.keras")
BREAST_MODEL_PATH = BASE_DIR / os.getenv("MODEL_PATH_BREAST", "models/breast_model_86.keras")

# Classes
BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
BREAST_CLASSES = ["Benin (non-IDC)", "Cancer (IDC+)"]

# Couleurs pour l'affichage
BRAIN_COLORS = {
    "glioma": {"color": "#dc2626", "emoji": "🧠", "desc": "Tumeur maligne des cellules gliales"},
    "meningioma": {"color": "#2563eb", "emoji": "📘", "desc": "Tumeur des méninges (généralement bénigne)"},
    "notumor": {"color": "#10b981", "emoji": "✅", "desc": "Aucune tumeur détectée"},
    "pituitary": {"color": "#8b5cf6", "emoji": "🔮", "desc": "Tumeur de l'hypophyse"},
}

# ============================================
# CHARGEMENT DES MODÈLES
# ============================================
@st.cache_resource
def load_brain_model():
    return load_model(BRAIN_MODEL_PATH)

@st.cache_resource
def load_breast_model():
    return load_model(BREAST_MODEL_PATH)

# ============================================
# FONCTIONS DE PRÉTRAITEMENT
# ============================================
def preprocess_brain_image(image):
    """Prétraitement pour IRM cérébrale"""
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    return np.expand_dims(image, axis=0)

def preprocess_breast_image(image):
    """Prétraitement pour histopathologie du sein"""
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    return np.expand_dims(image, axis=0)

# ============================================
# INTERFACE STREAMLIT
# ============================================
st.set_page_config(
    page_title="OncoScan IA",
    page_icon="🩺",
    layout="wide"
)

# Injecter les polices Google Fonts et le CSS global avec fond dégradé pastel
st.markdown("""
    <link href="https://fonts.googleapis.com/css2?family=Anton&family=Jost:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap" rel="stylesheet">
    <style>
        /* Fond d'écran principal en dégradé pastel bleu-rose-violet */
        .stApp {
            background: linear-gradient(135deg, #a6c1ee 0%, #fbc2eb 50%, #d4b8f5 100%) !important;
            background-attachment: fixed !important;
        }
        
        /* Conteneur principal avec fond semi-transparent pour lisibilité */
        .main > div {
            background: rgba(255, 255, 255, 0.7);
            border-radius: 20px;
            padding: 1rem;
            margin: 0.5rem;
            backdrop-filter: blur(2px);
        }
        
        /* Polices globales */
        * {
            font-family: 'Jost', sans-serif;
        }
        
        h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            font-family: 'Anton', sans-serif !important;
            letter-spacing: 1px;
        }
        
        /* Titre principal avec dégradé */
        .main-title {
            background: linear-gradient(135deg, #ec489a, #8b5cf6, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-family: 'Anton', sans-serif;
            font-size: 3.5rem;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        
        /* Sous-titre */
        .subtitle {
            color: #374151;
            text-align: center;
            font-family: 'Jost', sans-serif;
            font-size: 1.1rem;
            font-weight: 500;
        }
        
        /* Sidebar styling avec fond transparent */
        .css-1d391kg, .css-1633tjr, [data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.92) !important;
            backdrop-filter: blur(10px);
            border-radius: 0 20px 20px 0;
        }
        
        /* Boutons personnalisés */
        .stButton > button {
            background: linear-gradient(135deg, #ec489a, #8b5cf6);
            color: white;
            font-family: 'Jost', sans-serif;
            font-weight: 600;
            border: none;
            border-radius: 12px;
            padding: 0.6rem 1.5rem;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(139, 92, 246, 0.3);
            background: linear-gradient(135deg, #db2777, #7c3aed);
        }
        
        /* Progress bar styling */
        .stProgress > div > div {
            background: linear-gradient(90deg, #ec489a, #8b5cf6, #3b82f6);
        }
        
        /* Radio buttons styling */
        .stRadio > div {
            gap: 0.5rem;
        }
        
        .stRadio label {
            font-family: 'Jost', sans-serif;
            font-weight: 500;
            color: #374151;
        }
        
        /* Metric cards */
        .metric-card {
            background: rgba(255, 255, 255, 0.8);
            border-radius: 15px;
            padding: 1rem;
            border-left: 4px solid;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
            margin-bottom: 0.8rem;
        }
        
        /* Footer styling */
        .footer {
            text-align: center;
            padding: 1.5rem;
            color: #374151;
            font-family: 'Jost', sans-serif;
            font-size: 0.85rem;
            border-top: 1px solid rgba(255,255,255,0.5);
            margin-top: 2rem;
        }
        
        /* Warning box styling */
        .stAlert {
            border-radius: 12px;
            font-family: 'Jost', sans-serif;
        }
        
        /* Custom sidebar titles */
        .sidebar-title {
            color: #08026A;
            font-family: 'Anton', sans-serif;
            font-size: 1.4rem;
            letter-spacing: 0.5px;
            margin-top: 1rem;
        }
        
        /* Result card animation */
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .result-card {
            animation: fadeInUp 0.5s ease-out;
        }
        
        /* File uploader styling */
        .stFileUploader {
            background: rgba(255,255,255,0.5);
            border-radius: 15px;
            padding: 0.5rem;
        }
        
        /* Image caption */
        .stImage figcaption {
            color: #374151 !important;
            font-weight: 500 !important;
        }
    </style>
""", unsafe_allow_html=True)

# Titre principal avec style
st.markdown('<h2 class="main-title">🩺 OncoScan AI</h2>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Tableau de bord clinique — Détection des tumeurs cérébrales (IRM) et du cancer du sein (histopathologie)</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar pour la navigation et affichage des métriques
# Charger `logo.png` depuis la racine `C:\Users\LENOVO\DL` et l'afficher centré
local_logo = BASE_DIR.parent / "logo.png"
if local_logo.exists():
    with open(local_logo, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    img_html = f'<div style="text-align:center; margin-bottom:8px;"><img src="data:image/png;base64,{b64}" style="width:120px; height:auto; display:block; margin:0 auto;" alt="logo"/></div>'
    st.sidebar.markdown(img_html, unsafe_allow_html=True)
else:
    # fallback to remote icon centered
    st.sidebar.markdown('<div style="text-align:center; margin-bottom:8px;"><img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcT4QxER25F--7VvmuywLzD_rpda9mrbe28lJba0dAzfLWrhVt4v" style="width:120px; height:auto; display:block; margin:0 auto;"/></div>', unsafe_allow_html=True)
st.sidebar.markdown('<h2 style="color: #77159E; font-family: Anton; text-align: center; margin-top:4px; font-size:1.6rem">OncoScan AI</h2>', unsafe_allow_html=True)
st.sidebar.caption("v2.0 · Tableau de bord clinique")
st.sidebar.markdown("---")

option = st.sidebar.radio(
    "Choisissez le type d'analyse :",
    ["🧠 Tumeurs cérébrales (IRM)", "🎗️ Cancer du sein (histopathologie)"]
)


def render_sidebar_metrics(opt):
    if opt == "🧠 Tumeurs cérébrales (IRM)":
        st.sidebar.markdown('<p class="sidebar-title">🏗️ Architecture</p>', unsafe_allow_html=True)
        st.sidebar.write("CNN personnalisé")
        st.sidebar.markdown('<p class="sidebar-title">📊 Performance (IRM cérébrales)</p>', unsafe_allow_html=True)
        st.sidebar.markdown(
            """
            <div class="metric-card" style="border-left-color: #9E1559;">
                <b>🎯 Accuracy</b>: 92%<br>
                <b>📈 F2</b>: 0.91<br>
                <b>📊 AUC</b>: 0.97
            </div>
            <div class="metric-card" style="border-left-color: #8b5cf6;">
                <b>🔍 Sensibilité par classe</b>:<br>
                &nbsp;&nbsp;• <span style="color: #10b981;">✅ Normal</span>: 100%<br>
                &nbsp;&nbsp;• <span style="color: #8b5cf6;">🔮 Pituitaire</span>: 99%<br>
                &nbsp;&nbsp;• <span style="color: #2563eb;">📘 Méningioma</span>: 91%<br>
                &nbsp;&nbsp;• <span style="color: #dc2626;">🧠 Gliome</span>: 76%
            </div>
            """, unsafe_allow_html=True
        )
        st.sidebar.markdown('<p class="sidebar-title">⚡ Seuils de confiance</p>', unsafe_allow_html=True)
        st.sidebar.markdown(
            """
            <div style="background: linear-gradient(90deg, #10b98120, #8b5cf620, #ec489a20); padding: 10px; border-radius: 10px;">
            • <span style="color: #10b981;">🟢 > 95%</span> — Résultat fortement suggestif<br>
            • <span style="color: #8b5cf6;">🟣 70 – 95%</span> — Contrôle recommandé<br>
            • <span style="color: #9E1559;">🔴 &lt; 70%</span> — Seconde lecture conseillée
            </div>
            """, unsafe_allow_html=True
        )
    else:
        st.sidebar.markdown('<p class="sidebar-title">🏗️ Architecture</p>', unsafe_allow_html=True)
        st.sidebar.write("CNN pour histopathologie")
        st.sidebar.markdown('<p class="sidebar-title">📊 Performance (Histopathologie)</p>', unsafe_allow_html=True)
        st.sidebar.markdown(
            """
            <div class="metric-card" style="border-left-color: #ec489a;">
                <b>🎯 Accuracy</b>: 88%<br>
                <b>📊 AUC</b>: 0.92
            </div>
            <div class="metric-card" style="border-left-color: #8b5cf6;">
                <b>🔍 Sensibilité par classe</b>:<br>
                &nbsp;&nbsp;• <span style="color: #10b981;">✅ Bénin</span>: 95%<br>
                &nbsp;&nbsp;• <span style="color: #dc2626;">⚠️ Cancer</span>: 86%
            </div>
            """, unsafe_allow_html=True
        )
        st.sidebar.markdown('<p class="sidebar-title">⚡ Seuils de confiance</p>', unsafe_allow_html=True)
        st.sidebar.markdown(
            """
            <div style="background: linear-gradient(90deg, #10b98120, #8b5cf620, #ec489a20); padding: 10px; border-radius: 10px;">
            • <span style="color: #10b981;">🟢 > 95%</span> — Résultat fortement suggestif<br>
            • <span style="color: #8b5cf6;">🟣 70 – 95%</span> — Contrôle recommandé<br>
            • <span style="color: #9E1559;">🔴 &lt; 70%</span> — Seconde lecture conseillée
            </div>
            """, unsafe_allow_html=True
        )

    st.sidebar.markdown("---")
    st.sidebar.warning(
        "⚠️ **Avertissement médical**\n\nCe système est un outil d'aide au diagnostic uniquement. Toute décision clinique doit être validée par un professionnel de santé."
    )


render_sidebar_metrics(option)

# ============================================
# SECTION : TUMEURS CÉRÉBRALES
# ============================================
if option == "🧠 Tumeurs cérébrales (IRM)":
    st.markdown('<h2 style="color: #9E1559; font-family: Anton;">🧠 Détection des tumeurs cérébrales</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #374151; font-family: Jost; font-weight: 500;">Chargez une image IRM pour analyser la présence d\'une tumeur.</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choisissez une image IRM",
        type=["jpg", "jpeg", "png"],
        key="brain"
    )
    
    if uploaded_file is not None:
        # Lire l'image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Afficher l'image
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Image chargée", use_column_width=True)
        
        # Bouton d'analyse
        if st.button("🔬 Analyser l'IRM", type="primary"):
            with st.spinner("Analyse en cours..."):
                # Prétraitement et prédiction
                processed = preprocess_brain_image(image)
                model = load_brain_model()
                predictions = model.predict(processed)[0]
                predicted_class = BRAIN_CLASSES[np.argmax(predictions)]
                confidence = float(np.max(predictions)) * 100
            
            # Affichage des résultats
            with col2:
                info = BRAIN_COLORS.get(predicted_class, {})
                emoji = info.get("emoji", "")
                color = info.get("color", "#333")
                desc = info.get("desc", "")
                
                st.markdown(f"""
                <div class="result-card" style="background: linear-gradient(135deg, {color}08, {color}15); padding: 25px; border-radius: 20px; border: 2px solid {color};">
                    <h2 style="color: {color}; text-align: center; font-family: Anton; letter-spacing: 1px;">{emoji} {predicted_class.upper()}</h2>
                    <p style="text-align: center; font-size: 1.2rem;"><strong style="color: {color};">Confiance : {confidence:.1f}%</strong></p>
                    <hr style="border-color: {color}40;">
                    <p style="text-align: center; font-family: Jost;"><small>{desc}</small></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Barre de confiance
                st.progress(confidence / 100)
                
                # Tous les scores
                st.markdown(f'<p style="color: #8b5cf6; font-weight: 600; margin-top: 1rem;">📋 <strong>Détail des scores :</strong></p>', unsafe_allow_html=True)
                for cls, prob in zip(BRAIN_CLASSES, predictions):
                    bar_color = "#9E1559" if "glioma" in cls else "#8b5cf6" if "pituitary" in cls else "#2563eb" if "meningioma" in cls else "#10b981"
                    st.markdown(f"""
                    <div style="margin: 8px 0;">
                        <span style="font-family: Jost;">{cls}: <strong style="color: {bar_color};">{prob*100:.1f}%</strong></span>
                        <div style="background: #e5e7eb; border-radius: 10px; height: 6px; overflow: hidden;">
                            <div style="background: {bar_color}; width: {prob*100}%; height: 6px; border-radius: 10px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# ============================================
# SECTION : CANCER DU SEIN
# ============================================
else:
    st.markdown('<h2 style="color: #9E1559; font-family: Anton;">🎗️ Détection du cancer du sein</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #374151; font-family: Jost; font-weight: 500;">Chargez une image histopathologique pour détecter le carcinome canalaire invasif (IDC).</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choisissez une image histopathologique",
        type=["jpg", "jpeg", "png"],
        key="breast"
    )
    
    if uploaded_file is not None:
        # Lire l'image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Afficher l'image
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Image chargée", use_column_width=True)
        
        # Bouton d'analyse
        if st.button("🔬 Analyser l'image", type="primary"):
            with st.spinner("Analyse en cours..."):
                processed = preprocess_breast_image(image)
                model = load_breast_model()
                predictions = model.predict(processed)[0]
                predicted_class = BREAST_CLASSES[np.argmax(predictions)]
                confidence = float(np.max(predictions)) * 100
            
            with col2:
                if predicted_class == "Cancer (IDC+)":
                    color = "#dc2626"
                    emoji = "⚠️"
                    message = "Présence suspecte de cellules cancéreuses"
                    bg_gradient = "linear-gradient(135deg, #dc262608, #dc262615)"
                else:
                    color = "#10b981"
                    emoji = "✅"
                    message = "Aucune anomalie suspecte détectée"
                    bg_gradient = "linear-gradient(135deg, #10b98108, #10b98115)"
                
                st.markdown(f"""
                <div class="result-card" style="background: {bg_gradient}; padding: 25px; border-radius: 20px; border: 2px solid {color};">
                    <h2 style="color: {color}; text-align: center; font-family: Anton; letter-spacing: 1px;">{emoji} {predicted_class}</h2>
                    <p style="text-align: center; font-size: 1.2rem;"><strong style="color: {color};">Confiance : {confidence:.1f}%</strong></p>
                    <hr style="border-color: {color}40;">
                    <p style="text-align: center; font-family: Jost;"><small>{message}</small></p>
                </div>
                """, unsafe_allow_html=True)
                
                st.progress(confidence / 100)
                
                st.markdown(f'<p style="color: #8b5cf6; font-weight: 600; margin-top: 1rem;">📋 <strong>Détail des scores :</strong></p>', unsafe_allow_html=True)
                for cls, prob in zip(BREAST_CLASSES, predictions):
                    bar_color = "#dc2626" if "Cancer" in cls else "#10b981"
                    st.markdown(f"""
                    <div style="margin: 8px 0;">
                        <span style="font-family: Jost;">{cls}: <strong style="color: {bar_color};">{prob*100:.1f}%</strong></span>
                        <div style="background: #e5e7eb; border-radius: 10px; height: 6px; overflow: hidden;">
                            <div style="background: {bar_color}; width: {prob*100}%; height: 6px; border-radius: 10px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                if predicted_class == "Cancer (IDC+)":
                    st.warning("🔴 **Recommandation** : Consultation avec un anatomopathologiste recommandée.")
                else:
                    st.success("✅ **Recommandation** : Résultat rassurant. Suivi standard recommandé.")

# Footer
st.markdown("---")
st.markdown(
    '<p class="footer">© 2026 OncoScan IA - </p>',
    unsafe_allow_html=True
)