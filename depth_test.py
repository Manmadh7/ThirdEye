import cv2
import torch
import time
import numpy as np
import torch.nn.functional as F


# ==============================
# CONFIGURATION
# ==============================
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 720

MODEL_TYPE = "MiDaS_small"


# ==============================
# DEVICE
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("ThirdEye - MiDaS Depth Test")
print("=" * 60)
print(f"[DEPTH] Device: {device}")
print(f"[DEPTH] Model: {MODEL_TYPE}")
print("[DEPTH] Loading MiDaS model...")


# ==============================
# LOAD MiDaS
# ==============================
midas = torch.hub.load(
    "intel-isl/MiDaS",
    MODEL_TYPE,
    trust_repo=True
)

midas.to(device)
midas.eval()


# Load preprocessing transform
midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms",
    trust_repo=True
)

if MODEL_TYPE == "MiDaS_small":
    transform = midas_transforms.small_transform
else:
    transform = midas_transforms.default_transform


print("[DEPTH] MiDaS loaded successfully.")
print("[DEPTH] Starting camera...")
print("=" * 60)


# ==============================
# CAMERA
# ==============================
cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("[ERROR] Could not open camera.")
    exit()


# ==============================
# PERFORMANCE VARIABLES
# ==============================
frame_count = 0
depth_count = 0

total_depth_time = 0.0
last_depth_time = 0.0


# ==============================
# MAIN LOOP
# ==============================
while True:

    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Failed to read camera frame.")
        break

    frame_count += 1

    # Convert BGR -> RGB
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MiDaS preprocessing
    input_batch = transform(img_rgb).to(device)

    # ==============================
    # DEPTH INFERENCE
    # ==============================
    start_time = time.perf_counter()

    with torch.inference_mode():

        prediction = midas(input_batch)

        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth_time = time.perf_counter() - start_time

    depth_count += 1
    total_depth_time += depth_time
    last_depth_time = depth_time

    # Convert depth tensor -> NumPy
    depth = prediction.cpu().numpy()

    # ==============================
    # DEPTH VISUALIZATION
    # ==============================
    depth_normalized = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    depth_normalized = depth_normalized.astype(np.uint8)

    depth_colormap = cv2.applyColorMap(
        depth_normalized,
        cv2.COLORMAP_MAGMA
    )

    # ==============================
    # ADD INFORMATION
    # ==============================
    cv2.putText(
        frame,
        f"Depth inference: {depth_time:.3f}s",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        depth_colormap,
        "MiDaS Relative Depth",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        depth_colormap,
        "Brighter = generally closer",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ==============================
    # DISPLAY
    # ==============================
    cv2.imshow("ThirdEye - Camera", frame)
    cv2.imshow("ThirdEye - MiDaS Depth", depth_colormap)

    # Print timing every 10 depth frames
    if depth_count % 10 == 0:

        avg_depth = total_depth_time / depth_count

        print(
            f"[DEPTH] Frame {depth_count} | "
            f"Current: {depth_time:.3f}s | "
            f"Average: {avg_depth:.3f}s"
        )

    # Press Q to quit
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==============================
# CLEANUP
# ==============================
cap.release()
cv2.destroyAllWindows()


# ==============================
# FINAL PERFORMANCE
# ==============================
print("\n" + "=" * 60)
print("DEPTH TEST FINISHED")
print("=" * 60)

if depth_count > 0:

    average_depth = total_depth_time / depth_count

    print(f"Total camera frames : {frame_count}")
    print(f"Depth measurements  : {depth_count}")
    print(f"Average depth time  : {average_depth:.3f} seconds")
    print(f"Last depth time     : {last_depth_time:.3f} seconds")

    if average_depth > 0:
        print(
            f"Approx depth FPS   : "
            f"{1 / average_depth:.2f}"
        )

print("=" * 60)
print("NOTE: MiDaS gives RELATIVE depth, not meters.")
print("Actual distance calibration will be added later.")
print("=" * 60)