# Chest X-Ray Medical Image Classification using Deep Learning

This repository contains the full workflow and implementation of a Convolutional Neural Network (CNN) designed to automatically classify chest X-ray images, detecting the presence of pleural effusion.

## 🎯 Project Objective
The primary goal of this project is to build an automated diagnostic tool that distinguishes between healthy patients and those suffering from pleural effusion. Given the critical nature of medical diagnosis, the models are meticulously audited not just for raw accuracy, but for **clinical sensitivity** to minimize False Negatives (undiagnosed sick patients).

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

## 📁 Repository Structure
*   `PEC2_Notebook_Final.ipynb`: The fully reproducible Jupyter Notebook containing data loading, preprocessing, model training, evaluation, and clinical threshold sweeping. It supports dynamic pathing for Google Colab and Local environments.
*   `PEC2_articulo_ML_jose_fierro.pdf`: The formal IEEE-format academic paper detailing the mathematical and empirical justification of the models.
*   `analisis_umbrales.py`: An independent Python script used for rapid forensic threshold analysis.

## 🚀 How to Run
To run the notebook locally:
1. Clone this repository.
2. Ensure you have the dataset folder named `rxtorax` in the root directory.
3. Install dependencies: `pip install numpy matplotlib opencv-python torch keras scikit-learn`
4. Execute `PEC2_Notebook_Final.ipynb`.

---
*Created by José Fierro as part of the Master's curriculum.*
