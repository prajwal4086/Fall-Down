import cv2
import mediapipe as mp
import math
import winsound
import time

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Drawing utility
mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Timers for beep control
last_high_risk_beep = 0
last_danger_beep = 0

# Function to calculate shoulder tilt
def calculate_tilt(left_shoulder, right_shoulder):

    x1, y1 = left_shoulder
    x2, y2 = right_shoulder

    angle = math.degrees(
        math.atan2(y2 - y1, x2 - x1)
    )

    return int(angle)

while True:

    success, frame = cap.read()

    if not success:
        print("Camera not working")
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process pose
    results = pose.process(rgb_frame)

    status = "MONITORING..."
    danger_percent = 0

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        h, w, _ = frame.shape

        # Get shoulder landmarks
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
        cv2.circle(frame, left_point, 10, (0, 255, 0), -1)
        cv2.circle(frame, right_point, 10, (0, 255, 0), -1)

        # Draw line between shoulders
        cv2.line(frame, left_point, right_point, (255, 0, 0), 3)

        # Calculate tilt angle
        tilt_angle = calculate_tilt(
            left_point,
            right_point
        )

        # Correct angle
        abs_angle = abs(180 - abs(tilt_angle))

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

            # Beep every 5 seconds
            if current_time - last_high_risk_beep > 5:

                winsound.Beep(1200, 700)

                last_high_risk_beep = current_time

        # DANGEROUS FALL
        else:

            status = "DANGER! POSSIBLE FALL"
            danger_percent = 95

            # Continuous beep every 1 second
            if current_time - last_danger_beep > 1:

                winsound.Beep(2000, 800)

                last_danger_beep = current_time

        # Show tilt angle
        cv2.putText(
            frame,
            f"Tilt Angle: {abs_angle}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # Show danger percentage
        cv2.putText(
            frame,
            f"Danger Level: {danger_percent}%",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        # Show status
        cv2.putText(
            frame,
            status,
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        # Draw skeleton
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # Show output window
    cv2.imshow(
        "SMART AI FALL DETECTOR",
        frame
    )

    # Exit with q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()