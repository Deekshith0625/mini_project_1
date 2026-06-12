import tensorflow as tf

model = tf.keras.models.load_model("image_quality_model_final.h5")

model.save("image_quality_model.keras")

print("✅ Converted successfully!")