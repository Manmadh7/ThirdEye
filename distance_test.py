"""
ThirdEye - Distance Estimation Test
Uses YOLO11n + MiDaS Small + the initial calibration model.

Calibration data:
1.00 m -> mean depth 352.97
1.50 m -> mean depth 293.65
2.00 m -> mean depth 319.12
2.50 m -> mean depth 210.98

IMPORTANT:
This is an experimental approximate calibration, not a validated
metric-distance model.
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# -----------------------------
# Configuration
# -----------------------------
YOLO_MODEL = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.40
CAMERA_INDEX = 0

# Linear calibration:
# distance = SLOPE * depth + INTERCEPT
SLOPE = -0.0091016202
INTERCEPT = 4.4275146375

# -----------------------------
# MiDaS setup
# -----------------------------
print("=" * 65)
print("ThirdEye - Distance Estimation Test")
print("=" * 65)

device = torch.device("cpu")
print("[SYSTEM] Device:", device)

print("[YOLO] Loading model...")
yolo = YOLO(YOLO_MODEL)
print("[YOLO] Model loaded.")

print("[DEPTH] Loading MiDaS...")
midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small",
    trust_repo=True
)
midas.to(device)
midas.eval()

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms",
    trust_repo=True
)
transform = midas_transforms.small_transform

print("[DEPTH] MiDaS loaded.")

# -----------------------------
# Robust depth sampling
# -----------------------------
def robust_depth(depth_map, x1, y1, x2, y2):
    h, w = depth_map.shape

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w, int(x2))
    y2 = min(h, int(y2))

    if x2 <= x1 or y2 <= y1:
        return None

    # Use inner 60% of bounding box to reduce edge/background influence
    bw = x2 - x1
    bh = y2 - y1

    ix1 = int(x1 + 0.20 * bw)
    iy1 = int(y1 + 0.20 * bh)
    ix2 = int(x2 - 0.20 * bw)
    iy2 = int(y2 - 0.20 * bh)

    roi = depth_map[iy1:iy2, ix1:ix2]

    if roi.size == 0:
        return None

    values = roi.flatten().astype(np.float32)
    values = values[np.isfinite(values)]

    if len(values) < 10:
        return None

    # Remove extreme 20% tails
    low = np.percentile(values, 20)
    high = np.percentile(values, 80)

    filtered = values[(values >= low) & (values <= high)]

    if len(filtered) == 0:
        return None

    return float(np.median(filtered))


def depth_to_distance(depth):
    distance = SLOPE * depth + INTERCEPT

    # Avoid negative/zero display values
    return max(0.05, float(distance))


# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open camera.")

print()
print("[CAMERA] Camera started.")
print("[INFO] Press Q to quit.")
print()

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Could not read frame.")
        break

    frame_count += 1

    # YOLO detection
    results = yolo(
        frame,
        verbose=False,
        conf=CONFIDENCE_THRESHOLD
    )

    # MiDaS depth
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            name = yolo.names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Object center
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            frame_h, frame_w = frame.shape[:2]

            # Horizontal position
            if cx < frame_w / 3:
                horizontal = "LEFT"
            elif cx > 2 * frame_w / 3:
                horizontal = "RIGHT"
            else:
                horizontal = "CENTER"

            # Vertical position
            if cy < frame_h / 3:
                vertical = "UPPER"
            elif cy > 2 * frame_h / 3:
                vertical = "LOWER"
            else:
                vertical = "MIDDLE"

            depth = robust_depth(
                depth_map,
                x1, y1, x2, y2
            )

            if depth is None:
                continue

            distance = depth_to_distance(depth)

            label = (
                f"{name} {confidence:.2f} | "
                f"{horizontal} {vertical} | "
                f"Depth: {depth:.1f} | "
                f"Distance: {distance:.2f} m"
            )

            print(label)

            # Draw detection
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label
            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    cv2.imshow("ThirdEye - Distance Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print()
print("=" * 65)
print("Distance test stopped.")
print("=" * 65)
