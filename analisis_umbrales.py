import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import glob
import numpy as np
import cv2
import torch
import warnings
warnings.filterwarnings('ignore')

os.environ['KERAS_BACKEND'] = 'torch'
import keras
from keras.models import Sequential
from keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout, Input
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

np.random.seed(12345)
torch.manual_seed(12345)

base_dir = r"../rxtorax/rxtorax"
images, labels = [], []
classes = {'normal': 0, 'effusion': 1}

for cls, label in classes.items():
    pattern = os.path.join(base_dir, cls, '**', '*.png')
    for img_path in glob.glob(pattern, recursive=True):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img_array = cv2.resize(img, (64, 64)) / 255.0
            images.append(img_array)
            labels.append(label)

X = np.array(images).reshape(-1, 64, 64, 1)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=12345, stratify=y)

def build_model_1():
    model = Sequential([
        Input(shape=(64, 64, 1)),
        Conv2D(32, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_model_2():
    model = Sequential([
        Input(shape=(64, 64, 1)),
        Conv2D(32, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.20),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.20),
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.40),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

model1 = build_model_1()
model2 = build_model_2()

print("Entrenando CNN1 (Base) durante 25 epochs...")
model1.fit(X_train, y_train, epochs=25, batch_size=16, verbose=0)

print("Entrenando CNN2 (Avanzada) durante 25 epochs...")
model2.fit(X_train, y_train, epochs=25, batch_size=16, verbose=0)

print("\nPrediciendo sobre Test Set...")
preds1 = model1.predict(X_test, verbose=0).flatten()
preds2 = model2.predict(X_test, verbose=0).flatten()

umbrales = [0.5, 0.4, 0.3]

print("\n" + "="*65)
print(f"{'RESULTADOS COMPARATIVOS DE UMBRALES (TEST: 140 IMÁGENES)':^65}")
print("="*65)

def evaluar_umbral(preds, y_true, model_name):
    for u in umbrales:
        y_pred = (preds >= u).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp+fn) > 0 else 0
        spec = tn / (tn + fp) if (tn+fp) > 0 else 0
        acc = (tp + tn) / len(y_true)
        print(f"| {model_name:<5} | Umbral: {u:<4} | Acc: {acc*100:5.1f}% | Sens: {sens*100:5.1f}% | Spec: {spec*100:5.1f}% | FN: {fn:>2} | FP: {fp:>2} |")

evaluar_umbral(preds1, y_test, "CNN 1")
print("-" * 65)
evaluar_umbral(preds2, y_test, "CNN 2")
print("=" * 65)
