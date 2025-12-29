import cv2
from fer import FER

# Initialize emotion detector
detector = FER(mtcnn=False)

# Open webcam (Windows safe)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect top emotion in the frame
    emotion, score = detector.top_emotion(frame)

    label = emotion if emotion else "Detecting..."

    # Display emotion
    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Facial Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

