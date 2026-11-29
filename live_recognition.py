
import cv2
import torch
import torch.nn as nn
import numpy as np
import joblib
import mediapipe as mp
import time

# Load saved preprocessing objects
scaler = joblib.load("models/scaler.pkl")
encoder = joblib.load("models/label_encoder.pkl")

# Model architecture
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(126, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SignLanguageModel(len(encoder.classes_)).to(device)
model.load_state_dict(torch.load(
    "models/isl_model.pth", map_location=device
))
model.eval()

# MediaPipe hand detector
BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision
RunningMode = Vision.RunningMode

options = Vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

detector = Vision.HandLandmarker.create_from_options(options)

# Webcam
cap = cv2.VideoCapture(0)

start_time = time.time()
last_prediction = "No hand detected"
confidence = 0.0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int((time.time() - start_time) * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    landmarks = {
        "Left": None,
        "Right": None
    }

    if result.hand_landmarks:
        for i, hand in enumerate(result.hand_landmarks):
            side = result.handedness[i][0].category_name

            # Correct for mirrored webcam preview
            side = "Left" if side == "Right" else "Right"

            landmarks[side] = [
                coordinate
                for point in hand
                for coordinate in (point.x, point.y, point.z)
            ]

        features = []

        for side in ["Left", "Right"]:
            if landmarks[side] is None:
                features.extend([0.0] * 63)
            else:
                features.extend(landmarks[side])

        # Predict
        X = np.array(features, dtype=np.float32).reshape(1, -1)
        X = scaler.transform(X)

        tensor = torch.tensor(X, dtype=torch.float32).to(device)

        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = probabilities.max(dim=1)

        last_prediction = encoder.inverse_transform(
            [predicted.item()]
        )[0]
        confidence = confidence.item() * 100

        # Draw landmarks
        for hand in result.hand_landmarks:
            for point in hand:
                x = int(point.x * frame.shape[1])
                y = int(point.y * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

    else:
        last_prediction = "No hand detected"
        confidence = 0.0

    cv2.putText(
        frame,
        f"ISL Letter: {last_prediction}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.1f}%",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.imshow("ISL Recognition System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
