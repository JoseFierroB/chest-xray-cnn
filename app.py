import streamlit as st
import numpy as np
from PIL import Image
import cv2
import os

# Set Keras backend to PyTorch before importing Keras
os.environ['KERAS_BACKEND'] = 'torch'
import keras

st.set_page_config(
    page_title="Clasificador RX Torax",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constantes clínicas
THRESHOLD = 0.30
IMG_SIZE = 64
MODEL_PATH = "modelo_cnn_avanzado.keras"

# --- Sidebar ---
with st.sidebar:
    st.title("🫁 Proyecto: Chest X-Ray CNN")
    st.markdown("""
    Esta herramienta interactiva fue desarrollada como parte de la PEC 2 del curso de Machine Learning del **Máster en Bioinformática (UB-UOC)**.
    
    ### 🔬 Exploración del Modelo
    La app permite visualizar el comportamiento de una Red Neuronal Convolucional (CNN) básica entrenada con un dataset reducido. Se explora cómo ajustar el **umbral de decisión** afecta el balance entre Falsos Negativos y Falsos Positivos.
    - **Umbral de evaluación:** $0.30$
    
    *Nota: Este proyecto es estrictamente de carácter académico y demostrativo, diseñado para profundizar en prácticas de MLOps y experimentación.*
    """)
    st.info("Desarrollado por José Fierro.")

# --- Main App ---
st.title("Clasificación de Radiografías - Exploración ML")
st.markdown("Sube una imagen de rayos X de tórax para observar cómo la CNN evalúa la probabilidad de derrame pleural. Esta interfaz sirve como sandbox para futuras expansiones del proyecto universitario.")

@st.cache_resource
def load_trained_model():
    if os.path.exists(MODEL_PATH):
        return keras.models.load_model(MODEL_PATH)
    return None

def preprocess_image(image: Image.Image):
    """Convierte la imagen PIL a un array de numpy listo para el modelo."""
    # Convertir PIL a numpy array en escala de grises
    img_array = np.array(image.convert('L'))
    # Redimensionar a 64x64
    img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    # Normalización Min-Max [0,1]
    img_normalized = img_resized / 255.0
    # Añadir dimensiones para el batch (1, 64, 64, 1)
    return img_normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

model = load_trained_model()

if model is None:
    st.warning(f"⚠️ No se encontró el modelo entrenado (`{MODEL_PATH}`). Ejecuta `python main.py` primero para entrenar y guardar el modelo.")
else:
    uploaded_file = st.file_uploader("Sube una imagen de rayos X (Formato PNG/JPG)...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Radiografía Original")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
            
        with col2:
            st.subheader("Análisis de la IA")
            with st.spinner("Procesando imagen..."):
                input_tensor = preprocess_image(image)
                probabilidad = model.predict(input_tensor, verbose=0)[0][0]
                
                # Barra de progreso visual para la probabilidad
                st.progress(float(probabilidad), text=f"Probabilidad estimada de Derrame: {probabilidad*100:.1f}%")
                
                st.markdown("### Resultado del Modelo")
                if probabilidad >= THRESHOLD:
                    st.error(f"🚨 **Derrame Pleural (Positivo)**\nLa probabilidad supera el umbral de evaluación fijado en el notebook ({THRESHOLD}).")
                else:
                    st.success(f"✅ **Normal (Negativo)**\nLa probabilidad está por debajo del umbral de evaluación ({THRESHOLD}).")
                
                st.caption(f"Nota académica: En la PEC se demostró que un umbral de $0.30$ maximizaba el F1-Score en este dataset específico, en comparación con el estándar $0.50$.")
