import os
# Ensure torch backend for Keras
os.environ['KERAS_BACKEND'] = 'torch'
from keras.models import Sequential
from keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout, Input

def build_model_1(img_size=64):
    """
    Modelo 1 (Base): Arquitectura superficial con 2 capas convolucionales.
    """
    model = Sequential([
        Input(shape=(img_size, img_size, 1)),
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

def build_model_2(img_size=64):
    """
    Modelo 2 (Avanzado): Arquitectura más profunda con Dropout agresivo.
    """
    model = Sequential([
        Input(shape=(img_size, img_size, 1)),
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
