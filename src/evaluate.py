import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

def evaluar_umbral(preds, y_true, model_name, umbrales=[0.5, 0.4, 0.3]):
    """
    Evalúa múltiples umbrales de decisión y muestra las métricas.
    """
    for u in umbrales:
        y_pred = (preds >= u).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        sens = tp / (tp + fn) if (tp+fn) > 0 else 0
        spec = tn / (tn + fp) if (tn+fp) > 0 else 0
        prec = tp / (tp + fp) if (tp+fp) > 0 else 0
        f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0
        
        print(f"| {model_name:<5} | Umbral: {u:<4} | F1: {f1:.3f} | Sens: {sens*100:5.1f}% | Spec: {spec*100:5.1f}% | FN: {fn:>2} | FP: {fp:>2} |")

def plot_training(history, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title(f'{title} - Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title(f'{title} - Loss')
    ax2.legend()
    
    file_name = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curves(y_test, preds1, preds2, auc1, auc2):
    fpr1, tpr1, _ = roc_curve(y_test, preds1)
    fpr2, tpr2, _ = roc_curve(y_test, preds2)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr1, tpr1, label=f'Modelo 1 AUC = {auc1:.3f}', linestyle='--', color='#2E86AB', lw=2)
    plt.plot(fpr2, tpr2, label=f'Modelo 2 AUC = {auc2:.3f}', color='#A23B72', lw=2)
    plt.plot([0, 1], [0, 1], 'k:', alpha=0.5)
    plt.title('Comparativa ROC Verdadera')
    plt.xlabel('Tasa de Falsos Positivos')
    plt.ylabel('Tasa de Verdaderos Positivos')
    plt.legend(loc='lower right')
    plt.savefig('fig2_curvas_roc.png', dpi=300, bbox_inches='tight')
    plt.show()
