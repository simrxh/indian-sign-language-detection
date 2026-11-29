
import cv2
import mediapipe as mp
import csv
import os

# CONFIGURATION
MODEL_PATH = "models/hand_landmarker.task"
DATASET_PATH = "dataset/isl_landmarks.csv"

os.makedirs("dataset", exist_ok=True)

headers = (
    ["label", "num_hands"] +
    [
        f"{hand}_{point}_{axis}"
        for hand in ["hand1", "hand2"]
        for point in range(21)
        for axis in ["x", "y", "z"]
    ]
)

if not os.path.exists(DATASET_PATH):
    with open(DATASET_PATH, "w", newline="") as f:
        csv.writer(f).writerow(headers)

# MEDIAPIPE SETUP
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# CAMERA
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

label = input("Enter ISL sign label: ").strip().upper()

if not label:
    raise ValueError("Label cannot be empty")

print("\nSPACE = Start/Pause recording")
print("Q = Quit")

collecting = False
count = 0
frame_count = 0

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# DATA COLLECTION
with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()

        if not success:
            break

        # Mirror webcam preview
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(frame_count * 1000 / fps)
        frame_count += 1

        results = landmarker.detect_for_video(mp_image, timestamp)

        detected_hands = results.hand_landmarks or []
        handedness = results.handedness or []

        height, width, _ = frame.shape

        # Store hands by actual handedness
        hand_data = {
            "Left": None,
            "Right": None
        }

        for i, hand in enumerate(detected_hands):

            # MediaPipe handedness is reversed for mirrored input
            side = handedness[i][0].category_name
            side = "Left" if side == "Right" else "Right"

            coordinates = []

            points = []

            for point in hand:
                x = int(point.x * width)
                y = int(point.y * height)

                points.append((x, y))

                coordinates.extend([
                    point.x,
                    point.y,
                    point.z
                ])

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

            for start, end in connections:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

            hand_data[side] = coordinates

            cv2.putText(
                frame,
                side,
                (points[0][0], points[0][1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        # Fixed order: Left hand first, Right hand second
        all_coordinates = []

        for side in ["Left", "Right"]:
            if hand_data[side] is not None:
                all_coordinates.extend(hand_data[side])
            else:
                all_coordinates.extend([0.0] * 63)

        num_hands = len(detected_hands)

        # Save data
        if collecting and num_hands > 0:

            row = [label, num_hands] + all_coordinates

            with open(DATASET_PATH, "a", newline="") as f:
                csv.writer(f).writerow(row)

            count += 1

        # DISPLAY
        status = "RECORDING" if collecting else "PAUSED"

        cv2.putText(
            frame,
            f"Sign: {label} | {status}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Hands detected: {num_hands}/2",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Samples: {count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("ISL Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            collecting = not collecting

        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("\nCollection finished!")
print("Label:", label)
print("Samples:", count)
