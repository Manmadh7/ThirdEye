import cv2
import torch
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
TARGET_CLASS = "bottle"

CONFIDENCE_THRESHOLD = 0.50

DEPTH_MODEL = "MiDaS_small"

# Number of valid samples to collect
SAMPLES_REQUIRED = 30

# Inner bounding-box percentage
INNER_BOX_RATIO = 0.60


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("ThirdEye - Automatic Depth Calibration")
print("=" * 65)
print(f"[SYSTEM] Device: {device}")
print(f"[CALIBRATION] Target object: {TARGET_CLASS}")
print("=" * 65)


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
# ASK REAL DISTANCE
# ============================================================

while True:

    distance_input = input(
        "\nEnter actual bottle distance in meters "
        "(example: 2.5): "
    ).strip()

    try:
        real_distance = float(distance_input)

        if real_distance <= 0:
            raise ValueError

        break

    except ValueError:

        print("Please enter a valid positive number.")


print()
print("=" * 65)
print(f"TARGET DISTANCE: {real_distance:.2f} meters")
print(f"Collecting {SAMPLES_REQUIRED} samples...")
print("Keep the bottle STILL.")
print("=" * 65)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

if not cap.isOpened():

    print("[ERROR] Camera could not be opened.")
    exit()


# ============================================================
# DEPTH SAMPLING FUNCTION
# ============================================================

def get_robust_depth(depth_map, x1, y1, x2, y2):

    height, width = depth_map.shape

    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    box_width = x2 - x1
    box_height = y2 - y1

    margin_x = int(
        box_width *
        (1 - INNER_BOX_RATIO) / 2
    )

    margin_y = int(
        box_height *
        (1 - INNER_BOX_RATIO) / 2
    )

    ix1 = x1 + margin_x
    ix2 = x2 - margin_x

    iy1 = y1 + margin_y
    iy2 = y2 - margin_y

    roi = depth_map[
        iy1:iy2,
        ix1:ix2
    ]

    if roi.size == 0:
        return None

    values = roi.flatten()

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 10:
        return None

    # Remove extreme values
    lower = np.percentile(values, 20)
    upper = np.percentile(values, 80)

    filtered = values[
        (values >= lower) &
        (values <= upper)
    ]

    if len(filtered) == 0:
        return None

    return float(
        np.median(filtered)
    )


# ============================================================
# VARIABLES
# ============================================================

depth_values = []

frame_count = 0


# ============================================================
# MAIN LOOP
# ============================================================

while len(depth_values) < SAMPLES_REQUIRED:

    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Camera frame failed.")
        break

    frame_count += 1

    display = frame.copy()


    # ========================================================
    # DEPTH
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    depth_input = depth_transform(
        rgb
    ).to(device)

    with torch.inference_mode():

        prediction = midas(
            depth_input
        )

        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth_map = prediction.cpu().numpy()


    # ========================================================
    # YOLO
    # ========================================================

    results = yolo.predict(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )


    bottle_found = False


    # ========================================================
    # FIND BOTTLE
    # ========================================================

    for result in results:

        for box in result.boxes:

            class_id = int(
                box.cls[0]
            )

            class_name = yolo.names[
                class_id
            ]

            confidence = float(
                box.conf[0]
            )

            if class_name != TARGET_CLASS:
                continue

            if confidence < CONFIDENCE_THRESHOLD:
                continue


            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )


            robust_depth = get_robust_depth(
                depth_map,
                x1,
                y1,
                x2,
                y2
            )


            if robust_depth is None:
                continue


            bottle_found = True


            # =================================================
            # COLLECT SAMPLE
            # =================================================

            depth_values.append(
                robust_depth
            )

            sample_number = len(
                depth_values
            )


            print(
                f"[SAMPLE {sample_number:02d}/"
                f"{SAMPLES_REQUIRED}] "
                f"Depth = {robust_depth:.2f}"
            )


            # =================================================
            # DRAW
            # =================================================

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = (
                f"bottle "
                f"{confidence:.2f} | "
                f"depth={robust_depth:.1f}"
            )

            cv2.putText(
                display,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            break

        if bottle_found:
            break


    # ========================================================
    # DISPLAY STATUS
    # ========================================================

    status = (
        f"Distance: {real_distance:.2f} m | "
        f"Samples: {len(depth_values)}/"
        f"{SAMPLES_REQUIRED}"
    )

    cv2.putText(
        display,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    if not bottle_found:

        cv2.putText(
            display,
            "Bottle not detected",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )


    cv2.imshow(
        "ThirdEye - Calibration",
        display
    )


    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        print("[INFO] Calibration cancelled.")
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()


# ============================================================
# RESULTS
# ============================================================

if len(depth_values) >= 5:

    values = np.array(
        depth_values
    )

    mean_depth = float(
        np.mean(values)
    )

    median_depth = float(
        np.median(values)
    )

    std_depth = float(
        np.std(values)
    )

    min_depth = float(
        np.min(values)
    )

    max_depth = float(
        np.max(values)
    )


    print("\n")
    print("=" * 65)
    print("CALIBRATION RESULT")
    print("=" * 65)

    print(
        f"Real distance : "
        f"{real_distance:.2f} m"
    )

    print(
        f"Samples       : "
        f"{len(values)}"
    )

    print(
        f"Mean depth    : "
        f"{mean_depth:.2f}"
    )

    print(
        f"Median depth  : "
        f"{median_depth:.2f}"
    )

    print(
        f"Std deviation : "
        f"{std_depth:.2f}"
    )

    print(
        f"Minimum depth : "
        f"{min_depth:.2f}"
    )

    print(
        f"Maximum depth : "
        f"{max_depth:.2f}"
    )

    print("=" * 65)

    print(
        f"\nCALIBRATION POINT:"
    )

    print(
        f"{real_distance:.2f} m "
        f"-> "
        f"{median_depth:.2f}"
    )

    print("=" * 65)


else:

    print(
        "\nNot enough valid samples "
        "were collected."
    )