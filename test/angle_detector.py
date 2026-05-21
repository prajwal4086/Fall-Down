import cv2
import mediapipe as mp
import math

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Function to calculate angle
def calculate_angle(a, b, c):

    ax, ay = a
    bx, by = b
    cx, cy = c

    angle = math.degrees(
        math.atan2(cy - by, cx - bx) -
        math.atan2(ay - by, ax - bx)
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return int(angle)

while True:

    success, frame = cap.read()

    if not success:
        break

    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process pose
    results = pose.process(rgb_frame)

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        # Get coordinates
        shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
        wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]

        h, w, _ = frame.shape

        shoulder_point = (int(shoulder.x * w), int(shoulder.y * h))
        elbow_point = (int(elbow.x * w), int(elbow.y * h))
        wrist_point = (int(wrist.x * w), int(wrist.y * h))

        # Calculate angle
        angle = calculate_angle(
            shoulder_point,
            elbow_point,
            wrist_point
        )

        # Draw angle text
        cv2.putText(
            frame,
            str(angle),
            elbow_point,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Draw landmarks
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # Show output
    cv2.imshow("AI Angle Detector", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()