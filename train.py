# ======================
# 1. IMPORTS
# ======================
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.metrics import Precision, Recall
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ======================
# 2. SETTINGS
# ======================
img_size = (224, 224)
batch_size = 16

# ======================
# 3. LOAD DATA
# ======================
train_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

val_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

# ======================
# 4. NORMALIZATION
# ======================
normalization_layer = layers.Rescaling(1./255)
train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
val_data = val_data.map(lambda x, y: (normalization_layer(x), y))

# ======================
# 5. AUGMENTATION (IMPROVED)
# ======================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])

# ======================
# 6. BASE MODEL
# ======================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

for layer in base_model.layers:
    layer.trainable = False

# ======================
# 7. BUILD MODEL
# ======================
model = models.Sequential([
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.6),
    layers.Dense(1, activation='sigmoid')
])

# ======================
# 8. COMPILE
# ======================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        Precision(name='precision'),
        Recall(name='recall')
    ]
)

# ======================
# 9. CALLBACKS
# ======================
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    min_lr=1e-6
)

# ======================
# 10. TRAIN
# ======================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)

# ======================
# 11. FINAL METRICS OUTPUT
# ======================
print("\n✅ FINAL TRAINING METRICS:")
print(f"Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Precision: {history.history['precision'][-1]:.4f}")
print(f"Recall: {history.history['recall'][-1]:.4f}")

print("\n✅ FINAL VALIDATION METRICS:")
print(f"Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Val Precision: {history.history['val_precision'][-1]:.4f}")
print(f"Val Recall: {history.history['val_recall'][-1]:.4f}")

# ======================
# 12. GRAPHS
# ======================

# Accuracy
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

# Loss
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()

# Precision
plt.figure()
plt.plot(history.history['precision'])
plt.plot(history.history['val_precision'])
plt.title("Precision")
plt.xlabel("Epoch")
plt.ylabel("Precision")
plt.legend(["Train", "Validation"])
plt.show()

# Recall
plt.figure()
plt.plot(history.history['recall'])
plt.plot(history.history['val_recall'])
plt.title("Recall")
plt.xlabel("Epoch")
plt.ylabel("Recall")
plt.legend(["Train", "Validation"])
plt.show()

# ======================
# 13. CONFUSION MATRIX
# ======================
y_true = []
y_pred = []

for images, labels in val_data:
    preds = model.predict(images)
    preds = (preds > 0.6).astype(int)  # improved threshold

    y_true.extend(labels.numpy())
    y_pred.extend(preds.flatten())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bad", "Good"]
)

disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ======================
# 14. CLASSIFICATION REPORT
# ======================
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# ======================
# 15. SAVE MODEL
# ======================
model.save("improved_model_final.h5")

print("✅ Model saved successfully!")