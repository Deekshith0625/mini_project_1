import face_recognition
import cv2

# Load reference image
ref_image = face_recognition.load_image_file("ref.jpg")
ref_encodings = face_recognition.face_encodings(ref_image)

if len(ref_encodings) == 0:
    print("❌ No face found in reference image")
    exit()

ref_encoding = ref_encodings[0]
print("✅ Reference face loaded")

# Load test image
test_image = face_recognition.load_image_file("test.jpg")
test_encodings = face_recognition.face_encodings(test_image)

if len(test_encodings) == 0:
    print("❌ No face found in test image")
    exit()

for i, enc in enumerate(test_encodings):
    distance = face_recognition.face_distance([ref_encoding], enc)[0]
    print(f"Face {i} distance: {distance}")

    if distance < 0.65:
        print("✅ SAME PERSON")
    else:
        print("❌ DIFFERENT PERSON")