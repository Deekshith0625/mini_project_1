import tensorflow as tf
import cv2
import numpy as np
import os

# Optional libraries
try:
    import face_recognition
    FACE_AVAILABLE = True
except:
    FACE_AVAILABLE = False

try:
    from deepface import DeepFace
    SMILE_AVAILABLE = True
except:
    SMILE_AVAILABLE = False

# ======================
# USER INPUT
# ======================
top_n = int(input("Enter number of best images: "))
if top_n <= 0:
    top_n = 5

use_face = input("Use face recognition? (y/n): ").lower() == 'y'

# ======================
# LOAD MODEL
# ======================
model = tf.keras.models.load_model("image_quality_model_final.h5")

# ======================
# LOAD REFERENCE FACE (OPTIONAL)
# ======================
ref_encoding = None

if use_face and FACE_AVAILABLE:
    ref_path = "reference/person.jpg"

    if os.path.exists(ref_path):
        ref_image = face_recognition.load_image_file(ref_path)
        encodings = face_recognition.face_encodings(ref_image)

        if len(encodings) > 0:
            ref_encoding = encodings[0]
            print("✅ Reference face loaded")
        else:
            print("❌ No face found in reference image")
            use_face = False
    else:
        print("❌ Reference image not found")
        use_face = False
else:
    use_face = False

# ======================
# FOLDERS
# ======================
input_folder = "test_images"
output_folder = "output/best"
os.makedirs(output_folder, exist_ok=True)

results = []

# ======================
# PROCESS IMAGES
# ======================
for filename in os.listdir(input_folder):
    path = os.path.join(input_folder, filename)

    img = cv2.imread(path)
    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ======================
    # FACE FILTER (OPTIONAL)
    # ======================
    face_detected = False

    if use_face:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)

        for enc in encodings:
            match = face_recognition.compare_faces([ref_encoding], enc, tolerance=0.5)
            if match[0]:
                face_detected = True
                break

        if not face_detected:
            continue  # skip image

    else:
        # even if not matching, check if face exists (for smile)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        face_detected = len(faces) > 0

    # ======================
    # 1. ML SCORE
    # ======================
    img_resized = cv2.resize(img, (224, 224))
    img_array = np.expand_dims(img_resized, axis=0) / 255.0
    ml_score = model.predict(img_array, verbose=0)[0][0]

    # ======================
    # 2. SHARPNESS
    # ======================
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_norm = min(sharpness / 1000, 1)

    # ======================
    # 3. BRIGHTNESS
    # ======================
    brightness = np.mean(gray)
    brightness_norm = brightness / 255

    # ======================
    # 4. SMILE DETECTION (ONLY IF FACE EXISTS)
    # ======================
    smile_score = 0

    if face_detected and SMILE_AVAILABLE:
        try:
            analysis = DeepFace.analyze(
                img,
                actions=['emotion'],
                enforce_detection=False
            )

            emotion = analysis[0]['dominant_emotion']

            if emotion == 'happy':
                smile_score = 1
            else:
                smile_score = 0

        except:
            smile_score = 0

    # ======================
    # 5. FINAL SCORE
    # ======================
    final_score = (
        0.35 * ml_score +        # reduced
        0.25 * sharpness_norm +  # increased importance
        0.25 * brightness_norm +
        0.15 * smile_score

    )

    results.append((filename, final_score, img))

    print(f"{filename} → Score: {final_score:.2f} | Smile: {smile_score}")

# ======================
# SORT RESULTS
# ======================
results.sort(key=lambda x: x[1], reverse=True)

top_n = min(top_n, len(results))

# ======================
# SAVE OUTPUT
# ======================
for i, (filename, score, img) in enumerate(results[:top_n]):
    cv2.imwrite(os.path.join(output_folder, f"best_{i}_{filename}"), img)

print(f"\n✅ Top {top_n} best images saved!")