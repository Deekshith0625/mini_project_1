# ======================
# 1. IMPORTS
# ======================
from ultralytics import YOLO
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score
)
import os

# ======================
# 2. LOAD MODEL
# ======================
model = YOLO("yolov8n-cls.pt")

# ======================
# 3. TRAIN MODEL
# ======================
results = model.train(
    data="dataset_yolo",
    epochs=10,
    imgsz=224
)

print("✅ Training Completed!")

# ======================
# 4. VALIDATE MODEL
# ======================
metrics = model.val()

print("\n✅ RAW YOLO METRICS:")
print(metrics)

# ======================
# 5. GET PREDICTIONS ON VALIDATION SET
# ======================
val_path = os.path.join("dataset_yolo", "val")

y_true = []
y_pred = []

# Loop through class folders
for class_idx, class_name in enumerate(os.listdir(val_path)):
    class_folder = os.path.join(val_path, class_name)

    for img_name in os.listdir(class_folder):
        img_path = os.path.join(class_folder, img_name)

        result = model(img_path)

        pred_class = int(result[0].probs.top1)

        y_pred.append(pred_class)
        y_true.append(class_idx)

# ======================
# 6. CALCULATE METRICS
# ======================
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted")
recall = recall_score(y_true, y_pred, average="weighted")

print("\n✅ FINAL VALIDATION METRICS:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

# ======================
# 7. CLASSIFICATION REPORT
# ======================
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# ======================
# 8. CONFUSION MATRIX
# ======================
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ======================
# 9. TRAINING GRAPHS (FROM YOLO LOGS)
# ======================
# YOLO saves training logs in runs/classify/train/
import pandas as pd

log_file = "runs/classify/train/results.csv"

if os.path.exists(log_file):
    df = pd.read_csv(log_file)

    # Plot metrics
    plt.figure()
    plt.plot(df["epoch"], df["metrics/accuracy_top1"])
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.show()

    plt.figure()
    plt.plot(df["epoch"], df["metrics/precision"])
    plt.title("Training Precision")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.show()

    plt.figure()
    plt.plot(df["epoch"], df["metrics/recall"])
    plt.title("Training Recall")
    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.show()

else:
    print("⚠️ results.csv not found. Graphs cannot be plotted.")