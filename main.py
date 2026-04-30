import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import random

MODEL_PATH = "hand_landmarker.task"

# El iskelet bağlantıları
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]

# Kalp animasyon frame'lerini yükle (PNG → BGRA)
def load_heart_frames():
    frames = []
    for i in range(4):
        img = cv2.imread(f"heart_frame_{i}.png", cv2.IMREAD_UNCHANGED)
        if img is not None:
            frames.append(img)
    return frames

# BGRA kalbi kareye yapıştır (alpha blend)
def overlay_image(bg, overlay, x, y):
    oh, ow = overlay.shape[:2]
    bh, bw = bg.shape[:2]

    # Ekran sınırlarını kontrol et
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + ow, bw), min(y + oh, bh)
    if x1 >= x2 or y1 >= y2:
        return

    ox1 = x1 - x
    oy1 = y1 - y
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    roi        = bg[y1:y2, x1:x2]
    heart_crop = overlay[oy1:oy2, ox1:ox2]

    if overlay.shape[2] == 4:
        alpha = heart_crop[:, :, 3:4] / 255.0
        color = heart_crop[:, :, :3]
        roi[:] = (color * alpha + roi * (1 - alpha)).astype(np.uint8)
    else:
        roi[:] = heart_crop

def count_fingers(landmarks):
    fingers = []
    fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        fingers.append(1 if landmarks[tip].y < landmarks[pip].y else 0)
    return sum(fingers)

def draw_hand(frame, landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 200, 255), 2)
    for (x, y) in points:
        cv2.circle(frame, (x, y), 5, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 5, (0, 150, 255), 1)

# Kalp parçacığı sınıfı
class Heart:
    def __init__(self, x, y):
        self.x = x + random.randint(-15, 15)  # Hafif yatay rastgele
        self.y = y
        self.vy = random.uniform(2.5, 4.5)    # Yukarı hız
        self.vx = random.uniform(-1.0, 1.0)   # Hafif yatay kayma
        self.life = 1.0                        # Opaklık (1.0 = tam görünür)
        self.frame_idx = 0
        self.frame_timer = 0
        self.size = random.randint(30, 50)     # Kalp boyutu

    def update(self):
        self.y -= self.vy
        self.x += self.vx
        self.life -= 0.018          # Her frame'de solar
        self.frame_timer += 1
        if self.frame_timer >= 6:   # Her 6 frame'de animasyon değişir
            self.frame_timer = 0
            self.frame_idx = (self.frame_idx + 1) % 4

    def is_dead(self):
        return self.life <= 0

    def draw(self, frame, heart_frames):
        if not heart_frames:
            return
        raw = heart_frames[self.frame_idx]
        # Boyutlandır
        heart = cv2.resize(raw, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        # Alpha kanalını opaklığa göre ayarla
        if heart.shape[2] == 4:
            heart = heart.copy()
            heart[:, :, 3] = (heart[:, :, 3] * self.life).astype(np.uint8)
        overlay_image(frame, heart, int(self.x - self.size // 2), int(self.y - self.size // 2))

# --- Başlangıç ---
heart_frames = load_heart_frames()
particles = []          # Aktif kalp parçacıkları
spawn_cooldown = 0      # Yeni kalp üretme sıklığı kontrolü

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    h, w, _ = frame.shape

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            draw_hand(frame, hand_landmarks)
            finger_count = count_fingers(hand_landmarks)

            wrist_x = int(hand_landmarks[0].x * w)
            wrist_y = int(hand_landmarks[0].y * h)
            cv2.putText(frame, f"Parmak: {finger_count}",
                        (wrist_x - 30, wrist_y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # 1 parmak açıksa kalp üret
            if finger_count == 1 and spawn_cooldown <= 0:
                for tip_idx in FINGER_TIPS[:1]:  # İlk parmak ucundan
                    tx = int(hand_landmarks[tip_idx].x * w)
                    ty = int(hand_landmarks[tip_idx].y * h)
                    particles.append(Heart(tx, ty))
                spawn_cooldown = 8  # 8 frame bekle (spam önleme)

    spawn_cooldown = max(0, spawn_cooldown - 1)

    # Parçacıkları güncelle ve çiz
    for p in particles:
        p.update()
        p.draw(frame, heart_frames)
    particles = [p for p in particles if not p.is_dead()]

    cv2.imshow("Hand Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
