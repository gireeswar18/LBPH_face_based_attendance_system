import cv2
import numpy as np
import mediapipe as mp

from mark_attendance import mark_attendace

model = cv2.face.LBPHFaceRecognizer_create()
model.read("./face_detection_model.yml")

label_map = np.load("./label_map.npy", allow_pickle=True).item()

mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not detected...")
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = detector.process(rgb)
    faces = results.detections

    if faces:
        for face in faces:
            box = face.location_data.relative_bounding_box

            x1 = int(box.xmin * w)
            y1 = int(box.ymin * h)
            x2 = int((box.xmin + box.width) * w)
            y2 = int((box.ymin + box.height) * h)

            x1 = max(x1, 0)
            y1 = max(y1, 0)
            x2 = min(x2, w)
            y2 = min(y2, h)

            cropped = frame[y1:y2, x1:x2]

            gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
            gray = cv2.resize(gray, (200, 200))

            label, confidence = model.predict(gray)

            if confidence < 40:
                color = (0, 255, 0)
                name = label_map[label]
            elif confidence < 70:
                name = "Maybe " + label_map[label]
                color = (0, 255, 255)
            else:
                color = (0, 0, 255)
                name = "Unknown"

            display_text = f"{name} ({round(confidence, 2)})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, display_text, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            

    cv2.imshow("Press 'm' to mark and 'q' to quit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('m'):
        if confidence < 40:
            mark_attendace(name)                
            
    if key == ord('q'):
        print("Quitting...")
        break

cap.release()
cv2.destroyAllWindows()