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
CONFIDENCE_THRESHOLD = 0.35

DEPTH_MODEL = "MiDaS_small"

# Process depth every N frames
DEPTH_EVERY_N_FRAMES = 2


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("ThirdEye - YOLO + MiDaS Depth Test")
print("=" * 65)
print(f"[SYSTEM] Device: {device}")


# ============================================================
# LOAD YOLO
# ============================================================

print("[YOLO] Loading model...")

yolo = YOLO(YOLO_MODEL)

print("[YOLO] Model loaded successfully.")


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

print("[DEPTH] MiDaS loaded successfully.")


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
print("Press Q to quit.")
print("=" * 65)


# ============================================================
# VARIABLES
# ============================================================

frame_count = 0

last_depth = None

yolo_total_time = 0.0
depth_total_time = 0.0

yolo_count = 0
depth_count = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Failed to read camera frame.")
        break

    frame_count += 1

    display_frame = frame.copy()


    # ========================================================
    # YOLO DETECTION
    # ========================================================

    yolo_start = time.perf_counter()

    results = yolo.predict(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    yolo_time = time.perf_counter() - yolo_start

    yolo_total_time += yolo_time
    yolo_count += 1


    # ========================================================
    # MiDaS DEPTH
    # ========================================================

    if frame_count % DEPTH_EVERY_N_FRAMES == 0:

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        depth_input = depth_transform(rgb).to(device)

        depth_start = time.perf_counter()

        with torch.inference_mode():

            prediction = midas(depth_input)

            prediction = F.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_time = time.perf_counter() - depth_start

        depth_total_time += depth_time
        depth_count += 1

        last_depth = prediction.cpu().numpy()


    # ========================================================
    # DRAW DETECTIONS + DEPTH
    # ========================================================

    if last_depth is not None:

        for result in results:

            boxes = result.boxes

            for box in boxes:

                confidence = float(box.conf[0])

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                # Bounding box
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Class
                class_id = int(box.cls[0])

                class_name = yolo.names[class_id]


                # =================================================
                # CLAMP BOUNDING BOX
                # =================================================

                x1 = max(0, min(x1, frame.shape[1] - 1))
                x2 = max(0, min(x2, frame.shape[1] - 1))

                y1 = max(0, min(y1, frame.shape[0] - 1))
                y2 = max(0, min(y2, frame.shape[0] - 1))


                if x2 <= x1 or y2 <= y1:
                    continue


                # =================================================
                # SAMPLE DEPTH
                # =================================================

                object_depth = last_depth[
                    y1:y2,
                    x1:x2
                ]

                if object_depth.size == 0:
                    continue


                # Remove extreme values
                depth_value = float(
                    np.median(object_depth)
                )


                # =================================================
                # OBJECT POSITION
                # =================================================

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                frame_center_x = frame.shape[1] // 2

                if center_x < frame_center_x - 100:
                    position = "LEFT"

                elif center_x > frame_center_x + 100:
                    position = "RIGHT"

                else:
                    position = "CENTER"


                # =================================================
                # RELATIVE DISTANCE CATEGORY
                # =================================================

                # This is NOT meters.
                # These thresholds are only for testing.

                depth_min = np.min(last_depth)
                depth_max = np.max(last_depth)

                if depth_max > depth_min:

                    normalized_depth = (
                        depth_value - depth_min
                    ) / (
                        depth_max - depth_min
                    )

                else:

                    normalized_depth = 0.5


                if normalized_depth > 0.70:
                    distance_label = "NEAR"

                elif normalized_depth > 0.40:
                    distance_label = "MEDIUM"

                else:
                    distance_label = "FAR"


                # =================================================
                # DRAW BOX
                # =================================================

                cv2.rectangle(
                    display_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )


                # =================================================
                # LABEL
                # =================================================

                label = (
                    f"{class_name} "
                    f"{confidence:.2f} | "
                    f"{position} | "
                    f"{distance_label}"
                )

                cv2.putText(
                    display_frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )


                # =================================================
                # PRINT TO TERMINAL
                # =================================================

                print(
                    f"[OBJECT] "
                    f"{class_name:<15} "
                    f"conf={confidence:.2f} "
                    f"position={position:<6} "
                    f"depth={depth_value:.3f} "
                    f"distance={distance_label}"
                )


    # ========================================================
    # PERFORMANCE DISPLAY
    # ========================================================

    cv2.putText(
        display_frame,
        f"YOLO: {yolo_time:.3f}s",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    if depth_count > 0:

        latest_depth_time = depth_total_time / depth_count

        cv2.putText(
            display_frame,
            f"MiDaS: {latest_depth_time:.3f}s",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )


    cv2.imshow(
        "ThirdEye - YOLO + MiDaS",
        display_frame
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


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("YOLO + MiDaS TEST FINISHED")
print("=" * 65)

print(f"Total frames : {frame_count}")

if yolo_count > 0:

    print(
        f"Average YOLO time : "
        f"{yolo_total_time / yolo_count:.3f}s"
    )

if depth_count > 0:

    print(
        f"Average MiDaS time : "
        f"{depth_total_time / depth_count:.3f}s"
    )

print("=" * 65)

print(
    "IMPORTANT: Distance values are RELATIVE "
    "and are NOT meters yet."
)