import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.metrics import Precision, Recall
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score

# ======================
# SETTINGS
# ======================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ======================
# LOAD DATA
# ======================
train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_yolo/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_yolo/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Normalize
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# ======================
# MODEL (DNN)
# ======================
model = models.Sequential([
    layers.Flatten(input_shape=(224, 224, 3)),

    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(128, activation='relu'),

    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
)

# ======================
# TRAIN
# ======================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ======================
# PLOTS
# ======================
# Accuracy
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Accuracy")
plt.show()

# Precision
plt.plot(history.history['precision'], label='train_precision')
plt.plot(history.history['val_precision'], label='val_precision')
plt.legend()
plt.title("Precision")
plt.show()

# Recall
plt.plot(history.history['recall'], label='train_recall')
plt.plot(history.history['val_recall'], label='val_recall')
plt.legend()
plt.title("Recall")
plt.show()

# ======================
# FINAL TRAINING METRICS
# ======================
train_preds = []
train_labels = []

for images, labels in train_ds:
    preds = model.predict(images)
    preds = (preds > 0.5).astype(int)

    train_preds.extend(preds.flatten())
    train_labels.extend(labels.numpy())

train_acc = accuracy_score(train_labels, train_preds)
train_prec = precision_score(train_labels, train_preds)
train_rec = recall_score(train_labels, train_preds)

print("\n✅ FINAL TRAINING METRICS:")
print(f"Accuracy: {train_acc:.4f}")
print(f"Precision: {train_prec:.4f}")
print(f"Recall: {train_rec:.4f}")

# ======================
# FINAL VALIDATION METRICS
# ======================
val_preds = []
val_labels = []

for images, labels in val_ds:
    preds = model.predict(images)
    preds = (preds > 0.5).astype(int)

    val_preds.extend(preds.flatten())
    val_labels.extend(labels.numpy())

val_acc = accuracy_score(val_labels, val_preds)
val_prec = precision_score(val_labels, val_preds)
val_rec = recall_score(val_labels, val_preds)

print("\n✅ FINAL VALIDATION METRICS:")
print(f"Val Accuracy: {val_acc:.4f}")
print(f"Val Precision: {val_prec:.4f}")
print(f"Val Recall: {val_rec:.4f}")

# ======================
# CLASSIFICATION REPORT
# ======================
print("\nClassification Report:")
print(classification_report(val_labels, val_preds))

# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(val_labels, val_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ======================
# SAVE MODEL
# ======================
model.save("dnn_model.h5")

# ======================
# TEST SINGLE IMAGE
# ======================
from tensorflow.keras.preprocessing import image

img_path = "test_image.jpg"  # change to your image path

img = image.load_img(img_path, target_size=(224,224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

print("\nPrediction Score:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Good Image")
else:
    print("Bad Image")