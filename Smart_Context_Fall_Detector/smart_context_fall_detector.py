import cv2
import mediapipe as mp
from ultralytics import YOLO
import math
import winsound
import time

# ---------------- LOAD YOLO MODEL ----------------

yolo_model = YOLO("yolov8l.pt")

# ---------------- MEDIAPIPE SETUP ----------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_draw = mp.solutions.drawing_utils

# ---------------- OPEN CAMERA ----------------

cap = cv2.VideoCapture(0)

# Improve camera quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------- SOUND TIMERS ----------------

last_warning_sound = 0
last_danger_sound = 0

# ---------------- IMPORTANT OBJECTS ----------------

important_objects = [
    "person",
    "chair",
    "bottle",
    "cell phone",
    "laptop",
    "book",
    "backpack",
    "mouse",
    "keyboard"
]

# ---------------- TILT FUNCTION ----------------

def calculate_tilt(left_shoulder, right_shoulder):

    x1, y1 = left_shoulder
    x2, y2 = right_shoulder

    angle = math.degrees(
        math.atan2(y2 - y1, x2 - x1)
    )

    return int(angle)

# ---------------- MAIN LOOP ----------------

while True:

    success, frame = cap.read()

    if not success:
        print("Camera not working")
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # ---------------- YOLO DETECTION ----------------

    yolo_results = yolo_model(
        frame,
        conf=0.20
    )

    annotated_frame = yolo_results[0].plot()

    detected_objects = []

    for box in yolo_results[0].boxes:

        class_id = int(box.cls[0])

        confidence = float(box.conf[0])

        class_name = yolo_model.names[class_id]

        # Focus only important objects
        if class_name in important_objects:

            detected_objects.append(
                f"{class_name} ({confidence:.2f})"
            )

    # ---------------- MEDIAPIPE POSE ----------------

    pose_results = pose.process(rgb_frame)

    status = "MONITORING..."
    danger_percent = 0

    if pose_results.pose_landmarks:

        landmarks = pose_results.pose_landmarks.landmark

        h, w, _ = frame.shape

        # Shoulder landmarks
        left_shoulder = landmarks[
            mp_pose.PoseLandmark.LEFT_SHOULDER
        ]

        right_shoulder = landmarks[
            mp_pose.PoseLandmark.RIGHT_SHOULDER
        ]

        # Convert to pixel coordinates
        left_point = (
            int(left_shoulder.x * w),
            int(left_shoulder.y * h)
        )

        right_point = (
            int(right_shoulder.x * w),
            int(right_shoulder.y * h)
        )

        # Draw shoulder points
        cv2.circle(
            annotated_frame,
            left_point,
            10,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            annotated_frame,
            right_point,
            10,
            (0, 255, 0),
            -1
        )

        # Draw shoulder line
        cv2.line(
            annotated_frame,
            left_point,
            right_point,
            (255, 0, 0),
            3
        )

        # Calculate tilt angle
        tilt_angle = calculate_tilt(
            left_point,
            right_point
        )

        # Correct angle
        abs_angle = abs(
            180 - abs(tilt_angle)
        )

        current_time = time.time()

        # ---------------- FALL ANALYSIS ----------------

        # NORMAL
        if abs_angle < 15:

            status = "NORMAL POSTURE"
            danger_percent = 0

        # UNSTABLE
        elif abs_angle < 35:

            status = "UNSTABLE POSTURE"
            danger_percent = 40

        # HIGH FALL RISK
        elif abs_angle < 55:

            status = "HIGH FALL RISK"
            danger_percent = 70

            # Every 5 seconds -> 2 beeps
            if current_time - last_warning_sound > 5:

                winsound.Beep(1200, 1000)

                winsound.Beep(1200, 1000)

                last_warning_sound = current_time

        # DANGEROUS FALL
        else:

            status = "DANGER! POSSIBLE FALL"
            danger_percent = 95

            # Continuous danger beeps
            if current_time - last_danger_sound > 1:

                winsound.Beep(2500, 5000)

                last_danger_sound = current_time

        # ---------------- CONTEXT ANALYSIS ----------------

        if any(
            "chair" in obj
            for obj in detected_objects
        ):

            status += " NEAR CHAIR"

        if any(
            "bottle" in obj
            for obj in detected_objects
        ):

            status += " OBJECT NEARBY"

        # ---------------- SHOW DETECTED OBJECTS ----------------

        y_position = 200

        for obj in detected_objects:

            cv2.putText(
                annotated_frame,
                obj,
                (20, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            y_position += 30

        # ---------------- DISPLAY TEXT ----------------

        # Tilt angle
        cv2.putText(
            annotated_frame,
            f"Tilt Angle: {abs_angle}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # Danger percentage
        cv2.putText(
            annotated_frame,
            f"Danger Level: {danger_percent}%",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        # Status
        cv2.putText(
            annotated_frame,
            status,
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        # Draw pose skeleton
        mp_draw.draw_landmarks(
            annotated_frame,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # ---------------- SHOW OUTPUT ----------------

    cv2.imshow(
        "SMART CONTEXT-AWARE FALL DETECTOR",
        annotated_frame
    )

    # Exit button
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- RELEASE ----------------

cap.release()
cv2.destroyAllWindows()