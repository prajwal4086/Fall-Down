import cv2
import mediapipe as mp
from ultralytics import YOLO
import math
import winsound
import time
import pyttsx3
import pywhatkit
from plyer import notification

# ---------------- VOICE ENGINE ----------------

engine = pyttsx3.init()

# Improve voice speed
engine.setProperty('rate', 150)

# ---------------- YOLO MODEL ----------------

yolo_model = YOLO("yolov8l.pt")

# ---------------- MEDIAPIPE ----------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_draw = mp.solutions.drawing_utils

# ---------------- CAMERA ----------------

cap = cv2.VideoCapture(0)

# Improve camera quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------- TIMERS ----------------

last_warning_sound = 0
last_danger_sound = 0
last_voice_time = 0
last_notification_time = 0
last_whatsapp_time = 0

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

# ---------------- BODY ANGLE FUNCTION ----------------

def calculate_body_angle(shoulder, hip):

    x1, y1 = shoulder
    x2, y2 = hip

    angle = math.degrees(
        math.atan2(y2 - y1, x2 - x1)
    )

    angle = abs(angle)

    # Correct vertical posture angle
    corrected_angle = abs(90 - angle)

    return int(corrected_angle)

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

    # ---------------- YOLO OBJECT DETECTION ----------------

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

        if class_name in important_objects:

            detected_objects.append(
                f"{class_name} ({confidence:.2f})"
            )

    # ---------------- MEDIAPIPE POSE DETECTION ----------------

    pose_results = pose.process(rgb_frame)

    status = "MONITORING..."
    danger_percent = 0

    if pose_results.pose_landmarks:

        landmarks = pose_results.pose_landmarks.landmark

        h, w, _ = frame.shape

        # LEFT BODY LANDMARKS
        shoulder = landmarks[
            mp_pose.PoseLandmark.LEFT_SHOULDER
        ]

        hip = landmarks[
            mp_pose.PoseLandmark.LEFT_HIP
        ]

        # Convert to pixel coordinates
        shoulder_point = (
            int(shoulder.x * w),
            int(shoulder.y * h)
        )

        hip_point = (
            int(hip.x * w),
            int(hip.y * h)
        )

        # Draw body points
        cv2.circle(
            annotated_frame,
            shoulder_point,
            10,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            annotated_frame,
            hip_point,
            10,
            (0, 255, 0),
            -1
        )

        # Draw body line
        cv2.line(
            annotated_frame,
            shoulder_point,
            hip_point,
            (255, 0, 0),
            4
        )

        # ---------------- BODY ANGLE ----------------

        body_angle = calculate_body_angle(
            shoulder_point,
            hip_point
        )

        current_time = time.time()

        # ---------------- FALL ANALYSIS ----------------

        # NORMAL
        if body_angle < 20:

            status = "NORMAL POSTURE"
            danger_percent = 0

        # WARNING LEVEL
        elif body_angle < 35:

            status = "WARNING: UNSTABLE POSTURE"
            danger_percent = 40

            # Voice warning every 8 sec
            if current_time - last_voice_time > 8:

                engine.say(
                    "Warning. Please maintain balance."
                )

                engine.runAndWait()

                last_voice_time = current_time

        # HIGH FALL RISK
        elif body_angle < 50:

            status = "HIGH FALL RISK"
            danger_percent = 70

            # Warning beep every 5 sec
            if current_time - last_warning_sound > 5:

                winsound.Beep(1500, 500)

                winsound.Beep(1500, 500)

                last_warning_sound = current_time

            # Voice warning
            if current_time - last_voice_time > 8:

                engine.say(
                    "Warning. You may fall down."
                )

                engine.runAndWait()

                last_voice_time = current_time

        # FALL DETECTED
        else:

            status = "PERSON FALL DETECTED"
            danger_percent = 95

            # Continuous emergency alarm
            if current_time - last_danger_sound > 1:

                winsound.Beep(2500, 3000)

                last_danger_sound = current_time

            # Voice alert 5 times
            if current_time - last_voice_time > 10:

                for i in range(5):

                    engine.say(
                        "Emergency. Person fall detected."
                    )

                engine.runAndWait()

                last_voice_time = current_time

            # Desktop notification
            if current_time - last_notification_time > 10:

                notification.notify(
                    title="EMERGENCY ALERT",
                    message="Person fall detected!",
                    timeout=10
                )

                last_notification_time = current_time

            # WhatsApp emergency alert
            if current_time - last_whatsapp_time > 30:

                pywhatkit.sendwhatmsg_instantly(
                    "+919353671382",
                    "🚨 Emergency Alert!\nPerson fall detected.\nPlease check immediately."
                )

                last_whatsapp_time = current_time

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

        # ---------------- SHOW OBJECTS ----------------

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

        # Body angle
        cv2.putText(
            annotated_frame,
            f"Body Angle: {body_angle}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # Danger level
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
        "FINAL SMART AI SAFETY SYSTEM",
        annotated_frame
    )

    # Exit with q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- RELEASE ----------------

cap.release()
cv2.destroyAllWindows()