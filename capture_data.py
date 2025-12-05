import os
import cv2
import mediapipe as mp

# our dataset
dataset_dir = "./dataset"

# face detection model
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

student_name = str(input("Enter student name: ")).strip()

student_dir = os.path.join(dataset_dir, student_name)
os.makedirs(student_dir, exist_ok=True)

print(f"Student data will be stored in {student_dir}")

# start capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not turn on camera...")
    exit()

count = 1
max_count = 20

print("Press 'c' to capture and 'q' to quit")

# capture
while True:
    success, frame = cap.read()
    h, w, _ = frame.shape

    if not success:
        print("Failed to grab frame...")
        break

    # convert to RGB to feed model
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    faces = results.detections
    
    # setting color to line
    if not faces:
        color = (0, 255, 255)
    elif len(faces) == 1:
        color = (0, 255, 0)
    else:
        color = (0, 0, 255)

    # bounding box
    if faces:
        for face in faces:
            box = face.location_data.relative_bounding_box

            x1 = int(box.xmin * w)
            y1 = int(box.ymin * h)
            x2 = int((box.xmin + box.width) * w)
            y2 = int((box.ymin + box.height) * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    if not faces:
        msg = "NO FACE DETECTED"
    elif len(faces) == 1:
        msg = "PERFECT"
    else:
        msg = "MULTIPLE FACES DETECTED"
    
    cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.imshow("Face capture starts", frame)

    key = cv2.waitKey(1) & 0xFF

    # for capturing
    if key == ord('c'):
        if not faces:
            print("No face detected")
            continue
        if len(faces) > 1:
            print("Multiple faces detected")
            continue

        img_name = os.path.join(student_dir, f"img_{count}.jpg")
        cv2.imwrite(img_name, frame)

        print(f"Image {count} saved...")
        count += 1

        if count > max_count:
            print("Max images taken")
            break
    
    elif key == ord('q'):
        print("Quitting without enough images...")
        break

# release our camera
cap.release()
cv2.destroyAllWindows()