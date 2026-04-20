import os
import glob
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

def get_base_dir():
    if os.path.exists("rxtorax/rxtorax"):
        return "rxtorax/rxtorax"
    elif os.path.exists("../rxtorax/rxtorax"):
        return "../rxtorax/rxtorax"
    else:
        return "rxtorax"  # Default fallback

def load_data(img_size=64, test_split=0.20, random_state=12345):
    """
    Carga imágenes, las redimensiona y las normaliza usando Min-Max scaling.
    Devuelve X_train, X_test, y_train, y_test.
    """
    base_dir = get_base_dir()
    images, labels = [], []
    classes = {'normal': 0, 'effusion': 1}

    for cls, label in classes.items():
        pattern = os.path.join(base_dir, cls, '**', '*.png')
        for img_path in glob.glob(pattern, recursive=True):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img_array = cv2.resize(img, (img_size, img_size)) / 255.0
                images.append(img_array)
                labels.append(label)

    X = np.array(images).reshape(-1, img_size, img_size, 1)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test
