import cv2
import torch
import time
import numpy as np
import torch.nn.functional as F
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 960
FRAME_HEIGHT = 720

YOLO_MODEL = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.40

DEPTH_MODEL = "MiDaS_small"

DEPTH_EVERY_N_FRAMES = 2

# Use only the inner part of the bounding box
INNER_BOX_RATIO = 0.60


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("ThirdEye - Robust Depth Sampling Test")
print("=" * 65)
print(f"[SYSTEM] Device: {device}")


# ============================================================
# LOAD YOLO
# ============================================================

print("[YOLO] Loading model...")

yolo = YOLO(YOLO_MODEL)

print("[YOLO] Model loaded.")


# ============================================================
# LOAD MiDaS
# ============================================================

print("[DEPTH] Loading MiDaS...")

midas = torch.hub.load(
    "intel-isl/MiDaS",
    DEPTH_MODEL,
    trust_repo=True
)

midas.to(device)
midas.eval()

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms",
    trust_repo=True
)

depth_transform = midas_transforms.small_transform

print("[DEPTH] MiDaS loaded.")


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("[ERROR] Camera could not be opened.")
    exit()

print("[CAMERA] Camera started.")
print("=" * 65)
print("Move an object/person to different distances.")
print("Press Q to quit.")
print("=" * 65)


# ============================================================
# VARIABLES
# ============================================================

frame_count = 0

last_depth = None

last_print_time = 0


# ============================================================
# ROBUST DEPTH FUNCTION
# ============================================================

def get_robust_depth(depth_map, x1, y1, x2, y2):

    height, width = depth_map.shape

    # Clamp coordinates
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    box_width = x2 - x1
    box_height = y2 - y1

    # --------------------------------------------------------
    # Take inner 60% of bounding box
    # --------------------------------------------------------

    margin_x = int(box_width * (1 - INNER_BOX_RATIO) / 2)
    margin_y = int(box_height * (1 - INNER_BOX_RATIO) / 2)

    ix1 = x1 + margin_x
    ix2 = x2 - margin_x

    iy1 = y1 + margin_y
    iy2 = y2 - margin_y

    roi = depth_map[iy1:iy2, ix1:ix2]

    if roi.size == 0:
        return None

    # Flatten
    values = roi.flatten()

    # Remove NaN / infinity
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

    # --------------------------------------------------------
    # Remove extreme depth values
    # --------------------------------------------------------

    lower = np.percentile(values, 20)
    upper = np.percentile(values, 80)

    filtered = values[
        (values >= lower) &
        (values <= upper)
    ]

    if len(filtered) == 0:
        filtered = values

    # Median is robust against outliers
    median_depth = float(np.median(filtered))

    return median_depth


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Failed to read frame.")
        break

    frame_count += 1

    display = frame.copy()


    # ========================================================
    # YOLO
    # ========================================================

    results = yolo.predict(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )


    # ========================================================
    # MiDaS
    # ========================================================

    if frame_count % DEPTH_EVERY_N_FRAMES == 0:

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        depth_input = depth_transform(rgb).to(device)

        with torch.inference_mode():

            prediction = midas(depth_input)

            prediction = F.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        last_depth = prediction.cpu().numpy()


    # ========================================================
    # PROCESS DETECTED OBJECTS
    # ========================================================

    if last_depth is not None:

        for result in results:

            for box in result.boxes:

                confidence = float(box.conf[0])

                class_id = int(box.cls[0])

                class_name = yolo.names[class_id]

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # ------------------------------------------------
                # Robust depth
                # ------------------------------------------------

                depth_value = get_robust_depth(
                    last_depth,
                    x1,
                    y1,
                    x2,
                    y2
                )

                if depth_value is None:
                    continue


                # ------------------------------------------------
                # Position
                # ------------------------------------------------

                center_x = (x1 + x2) // 2

                frame_center = frame.shape[1] // 2

                if center_x < frame_center - 100:

                    position = "LEFT"

                elif center_x > frame_center + 100:

                    position = "RIGHT"

                else:

                    position = "CENTER"


                # ------------------------------------------------
                # Draw bounding box
                # ------------------------------------------------

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )


                # ------------------------------------------------
                # Display label
                # ------------------------------------------------

                label = (
                    f"{class_name} "
                    f"{confidence:.2f} | "
                    f"{position} | "
                    f"D:{depth_value:.1f}"
                )

                cv2.putText(
                    display,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )


                # ------------------------------------------------
                # Print only every 0.5 seconds
                # ------------------------------------------------

                current_time = time.time()

                if current_time - last_print_time > 0.5:

                    print(
                        f"[OBJECT] "
                        f"{class_name:<15} "
                        f"conf={confidence:.2f} | "
                        f"position={position:<6} | "
                        f"robust_depth={depth_value:.2f}"
                    )

                    last_print_time = current_time


    # ========================================================
    # INFORMATION
    # ========================================================

    cv2.putText(
        display,
        "Robust Depth Sampling",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        display,
        "Inner 60% + percentile filtering + median",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )


    cv2.imshow(
        "ThirdEye - Robust Depth",
        display
    )


    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 65)
print("ROBUST DEPTH TEST FINISHED")
print("=" * 65)
print("Next step: distance calibration")
print("=" * 65)