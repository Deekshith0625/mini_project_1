# ==========================
# 1. IMPORTS
# ==========================
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# ==========================
# 2. SETTINGS
# ==========================
dataset_path = "dataset"   # contains good/ and bad/
img_size = (224, 224)
batch_size = 32
epochs = 10

# ==========================
# 3. LOAD DATASET
# ==========================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

class_names = train_ds.class_names
print("Classes:", class_names)

# ==========================
# 4. OPTIMIZATION
# ==========================
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================
# 5. BUILD MODEL
# ==========================
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# ==========================
# 6. COMPILE MODEL
# ==========================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==========================
# 7. TRAIN MODEL
# ==========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# ==========================
# 8. FINAL ACCURACY PRINT
# ==========================
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print("\n✅ Final Training Accuracy: {:.2f}%".format(final_train_acc * 100))
print("✅ Final Validation Accuracy: {:.2f}%".format(final_val_acc * 100))

# ==========================
# 9. SAVE MODEL
# ==========================
model.save("model.h5")
print("Model saved as model.h5")

# ==========================
# 10. PLOT RESULTS
# ==========================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(epochs)

plt.figure()
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend()
plt.title('Accuracy')

plt.figure()
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend()
plt.title('Loss')

plt.show()
