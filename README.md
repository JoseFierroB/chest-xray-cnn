# Clasificación de Radiografías de Tórax con Deep Learning (Proyecto Universitario)

Este repositorio nace como parte de la PEC 2 (Prueba de Evaluación Continua) del curso de Machine Learning del **Máster en Bioinformática y Bioestadística de la UB-UOC**. 

Su propósito inicial fue implementar una Red Neuronal Convolucional (CNN) para detectar la presencia de derrame pleural en radiografías. Sin embargo, este repositorio se ha estructurado como un **proyecto vivo** (living repository). El objetivo es utilizar este trabajo universitario como base para profundizar conocimientos, explorar nuevas prácticas de MLOps y realizar nuevos análisis y experimentaciones a medida que pase el tiempo.

## 📊 Dataset
*   **Source:** A subset of 700 images derived from the public *NIH ChestXray14* dataset.
*   **Distribution:** Perfectly balanced (350 Normal, 350 Effusion).
*   **Preprocessing:** Images were resized to $64\times 64$ pixels, converted to grayscale (single channel), and normalized using Min-Max scaling $[0, 1]$ to ensure stable gradient propagation.

## 🧠 Architectures Developed
The project explores two different CNN architectures using **Keras** / **PyTorch**:
1.  **Baseline Model (CNN 1):** A shallow architecture with 2 convolutional layers.
2.  **Advanced Model (CNN 2):** A deeper architecture with 3 convolutional layers and aggressive `Dropout` regularization (up to $0.40$ in the dense layer) to prevent overfitting on the constrained dataset. *BatchNormalization* was actively avoided due to the small batch size ($16$).

## 📈 Key Findings & Clinical Threshold Tuning
While standard machine learning evaluation operates on a default threshold of $0.50$, medical applications demand custom calibrations. An exhaustive threshold analysis was performed on the Advanced Model to balance the F1-Score against the False Negative rate.

By shifting the decision threshold to **$0.30$**, the model demonstrated remarkable clinical elasticity:
*   **False Negatives** dropped drastically from 21 to 11.
*   **Sensitivity** peaked at $84.3\%$.
*   Surprisingly, this strict threshold also yielded the **highest global F1-Score ($0.803$)**, proving that we can prioritize patient safety without degrading statistical precision.

![Confusion Matrices](fig3_matrices_confusion.png)
![ROC Curves](fig2_curvas_roc.png)

## 📁 Repository Structure (Portfolio Edition)
*   `app.py`: **[NEW]** Interactive web application using Streamlit to demonstrate real-time inference on new X-ray images.
*   `main.py`: **[NEW]** Entry point to execute the complete end-to-end training and evaluation pipeline cleanly.
*   `src/`: **[NEW]** Modularized Python package containing `data.py`, `model.py`, `train.py`, and `evaluate.py`. This structure adheres to MLOps best practices.
*   `PEC2_Notebook_Final.ipynb`: The original, fully reproducible Jupyter Notebook detailing the entire research process.
*   `PEC2_articulo_ML_jose_fierro.pdf`: The formal IEEE-format academic paper detailing the mathematical and empirical justification of the models.
*   `requirements.txt`: Standardized dependency file for easy environment recreation.

## 🚀 How to Run

### 1. Interactive Web App (Streamlit)
To see the model in action without running training code:
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `streamlit run app.py`
4. Upload any chest X-ray image in the browser to get an instant clinical prediction.

*(Note: If the `modelo_cnn_avanzado.keras` weights file is missing, you must run the training pipeline first).*

### 2. Full Training Pipeline
To retrain the models from scratch:
1. Ensure you have the dataset folder named `rxtorax` accessible.
2. Install dependencies: `pip install -r requirements.txt`
3. Execute the modular script: `python main.py`
   *Alternatively, you can run `PEC2_Notebook_Final.ipynb` in Jupyter/Colab for a more visual step-by-step experience.*

---
*Created by José Fierro as part of the Master's curriculum.*
