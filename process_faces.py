import cv2
import os
import mediapipe as mp

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

input_dir = "./dataset"
output_dir = "./processed_images"

os.makedirs(output_dir, exist_ok=True)

detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

for student in os.listdir(input_dir):
    student_input_path = os.path.join(input_dir, student)
    student_output_path = os.path.join(output_dir, student)

    if not os.path.isdir(student_input_path):
        continue

    os.makedirs(student_output_path, exist_ok=True)

    for img_name in os.listdir(student_input_path):
        img_path = os.path.join(student_input_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        h, w, _ = img.shape

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        faces = results.detections

        if len(faces) == 0:
            print(f"No faces detected in {img_name}")
            continue

        face = results.detections[0]
        box = face.location_data.relative_bounding_box

        x1 = int(box.xmin * w)
        y1 = int(box.ymin * h)
        x2 = int((box.xmin + box.width) * w)
        y2 = int((box.ymin + box.height) * h)

        cropped = img[y1:y2, x1:x2]

        save_path = os.path.join(student_output_path, img_name)

        cv2.imwrite(save_path, cropped)

        print(f"Cropped img stored in: {save_path}")

print("\nProcessing completed...")