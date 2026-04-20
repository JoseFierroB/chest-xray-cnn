def train_model(model, X_train, y_train, X_test, y_test, epochs=25, batch_size=16):
    """
    Entrena un modelo compilado y devuelve el objeto history.
    """
    history = model.fit(
        X_train, y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_data=(X_test, y_test), 
        verbose=1
    )
    return history

def save_model(model, filepath):
    """
    Guarda los pesos del modelo en el archivo especificado.
    """
    model.save(filepath)
    print(f"Modelo guardado en {filepath}")
