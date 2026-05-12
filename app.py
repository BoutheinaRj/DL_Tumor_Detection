import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from tensorflow.keras.models import load_model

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

# Titre principal
st.title("🩺 OncoScan IA")
st.markdown("### Détection des tumeurs cérébrales (IRM) et du cancer du sein (histopathologie)")
st.markdown("---")

# Sidebar pour la navigation
st.sidebar.image("https://img.icons8.com/color/96/000000/brain.png", width=80)
st.sidebar.title("Navigation")
option = st.sidebar.radio(
    "Choisissez le type d'analyse :",
    ["🧠 Tumeurs cérébrales (IRM)", "🎗️ Cancer du sein (histopathologie)"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "⚠️ **Note clinique** : Cet outil est une aide à la décision. "
    "Tout diagnostic doit être confirmé par un médecin."
)

# ============================================
# SECTION : TUMEURS CÉRÉBRALES
# ============================================
if option == "🧠 Tumeurs cérébrales (IRM)":
    st.header("🧠 Détection des tumeurs cérébrales")
    st.markdown("Chargez une image IRM pour analyser la présence d'une tumeur.")
    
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
                emoji = info.get("emoji", "🧠")
                color = info.get("color", "#333")
                desc = info.get("desc", "")
                
                st.markdown(f"""
                <div style="background-color: {color}10; padding: 20px; border-radius: 15px; border: 2px solid {color};">
                    <h2 style="color: {color}; text-align: center;">{emoji} {predicted_class.upper()}</h2>
                    <p style="text-align: center;"><strong>Confiance : {confidence:.1f}%</strong></p>
                    <hr>
                    <p style="text-align: center;"><small>{desc}</small></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Barre de confiance
                st.progress(confidence / 100)
                
                # Tous les scores
                st.markdown("**Détail des scores :**")
                for cls, prob in zip(BRAIN_CLASSES, predictions):
                    st.write(f"- {cls}: {prob*100:.1f}%")

# ============================================
# SECTION : CANCER DU SEIN
# ============================================
else:
    st.header("🎗️ Détection du cancer du sein")
    st.markdown("Chargez une image histopathologique pour détecter le carcinome canalaire invasif (IDC).")
    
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
                    bg = "rgba(220,38,38,0.1)"
                else:
                    color = "#10b981"
                    emoji = "✅"
                    message = "Aucune anomalie suspecte détectée"
                    bg = "rgba(16,185,129,0.1)"
                
                st.markdown(f"""
                <div style="background-color: {bg}; padding: 20px; border-radius: 15px; border: 2px solid {color};">
                    <h2 style="color: {color}; text-align: center;">{emoji} {predicted_class}</h2>
                    <p style="text-align: center;"><strong>Confiance : {confidence:.1f}%</strong></p>
                    <hr>
                    <p style="text-align: center;"><small>{message}</small></p>
                </div>
                """, unsafe_allow_html=True)
                
                st.progress(confidence / 100)
                
                st.markdown("**Détail des scores :**")
                for cls, prob in zip(BREAST_CLASSES, predictions):
                    st.write(f"- {cls}: {prob*100:.1f}%")
                
                if predicted_class == "Cancer (IDC+)":
                    st.warning("🔴 **Recommandation** : Consultation avec un anatomopathologiste recommandée.")
                else:
                    st.success("✅ **Recommandation** : Résultat rassurant. Suivi standard recommandé.")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>© 2025 OncoScan IA - Boutheina Rjab</p>",
    unsafe_allow_html=True
)