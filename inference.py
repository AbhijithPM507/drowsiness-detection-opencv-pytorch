import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import mediapipe as mp

# ===========================
# CNN MODEL (SAME AS TRAINING)
# ===========================
class EyeCNN(nn.Module):
    def __init__(self):
        super(EyeCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


# ===========================
# LOAD MODEL
# ===========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EyeCNN().to(device)
model.load_state_dict(torch.load("eye_state_model.pth", map_location=device))
model.eval()

# ===========================
# TRANSFORM (MATCH TRAINING)
# ===========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((24, 24)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ===========================
# MEDIAPIPE FACE DETECTOR
# ===========================
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# ===========================
# WEBCAM
# ===========================
cap = cv2.VideoCapture(0)

# ===========================
# CALIBRATED PARAMETERS
# (based on your observed probs)
# ===========================
CLOSED_TH = 0.08        # closed eyes ≈ above this
OPEN_TH   = 0.05        # open eyes ≈ below this
FRAME_THRESHOLD = 30    # ~1–1.5 seconds

closed_frames = 0
status = "AWAKE"

# ===========================
# REAL-TIME LOOP
# ===========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # Safety bounds
            x, y = max(0, x), max(0, y)
            bw, bh = min(w - x, bw), min(h - y, bh)

            # Draw face box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 0), 2)

            # ===========================
            # CROP UPPER FACE (EYE REGION)
            # ===========================
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_img = gray[y:y + bh // 2, x:x + bw]

            # Improve lighting consistency
            face_img = cv2.equalizeHist(face_img)

            face_tensor = transform(face_img).unsqueeze(0).to(device)

            with torch.no_grad():
                prob = model(face_tensor).item()

            # ===========================
            # HYSTERESIS + TEMPORAL LOGIC
            # ===========================
            if prob > CLOSED_TH:
                closed_frames += 1
            elif prob < OPEN_TH:
                closed_frames = max(0, closed_frames - 1)
            # else: uncertain zone → do nothing

            label = "Closed" if prob > CLOSED_TH else "Open"

            cv2.putText(
                frame,
                f"{label} ({prob:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

    # ===========================
    # FINAL DROWSINESS DECISION
    # ===========================
    if closed_frames >= FRAME_THRESHOLD:
        status = "DROWSY"
    else:
        status = "AWAKE"

    if status == "DROWSY":
        cv2.putText(
            frame,
            "DROWSINESS ALERT!",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (0, 0, 255), 3
        )

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 255), 2
    )

    cv2.imshow("Drowsiness Detection (MediaPipe)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===========================
# CLEANUP
# ===========================
cap.release()
cv2.destroyAllWindows()
