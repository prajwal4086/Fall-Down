import cv2
from ultralytics import YOLO

# Load best YOLO model
model = YOLO("yolov8x.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# High quality camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while True:

    success, frame = cap.read()

    if not success:
        break

    # Run detection
    results = model(frame, conf=0.20)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow(
        "Advanced AI Object Detector",
        annotated_frame
    )

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()