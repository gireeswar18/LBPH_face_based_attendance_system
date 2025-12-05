import cv2
import os
import numpy as np

processed_img_dir = "./processed_images"
model_dir = "face_detection_model.yml"

faces = []
labels = []
label_map = {}
curr_label = 0

for student in os.listdir(processed_img_dir):
    student_img_path = os.path.join(processed_img_dir, student)

    if not os.path.isdir(student_img_path):
        continue

    label_map[curr_label] = student

    for img_name in os.listdir(student_img_path):
        img_path = os.path.join(student_img_path, img_name)
        img = cv2.imread(img_path)

        if img is None or img.size == 0:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (200, 200))

        faces.append(gray)
        labels.append(curr_label)

    curr_label += 1

faces = np.array(faces)
labels = np.array(labels)

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, labels)

recognizer.save(model_dir)

np.save("label_map.npy", label_map)

print("Trained successfully...")