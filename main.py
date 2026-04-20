from src.data import load_data
from src.model import build_model_2
from src.train import train_model, save_model
from src.evaluate import evaluar_umbral
from sklearn.metrics import roc_auc_score

def main():
    print("Iniciando pipeline de entrenamiento...")
    X_train, X_test, y_train, y_test = load_data()
    print("Datos cargados correctamente.")

    print("Construyendo el Modelo Avanzado (CNN 2)...")
    model = build_model_2()

    print("Entrenando el modelo...")
    train_model(model, X_train, y_train, X_test, y_test, epochs=25, batch_size=16)

    print("Guardando el modelo...")
    save_model(model, "modelo_cnn_avanzado.keras")

    print("Evaluando el modelo...")
    preds = model.predict(X_test, verbose=0).flatten()
    evaluar_umbral(preds, y_test, "CNN 2")

if __name__ == "__main__":
    main()
