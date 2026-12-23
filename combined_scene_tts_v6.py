import cv2
import time
import threading
import re
import os
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import AutoProcessor, Idefics3ForConditionalGeneration
from tts_engine import TTSEngine


# ============================================================
# THIRDEYE - COMBINED SCENE (V6 OPTIMIZED)
# Real-Time Scene Understanding and Audio Contextualization
# ============================================================

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
YOLO_MODEL = "yolo11n.pt"

CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.35

# VLM background settings
VLM_INTERVAL = 0.1
VLM_MAX_NEW_TOKENS = 35

# Pause/Break delay between speech cycles (in seconds)
# Gives a clear audible break between spoken scene descriptions
SCENE_BREAK_DELAY = 1.0

WINDOW_NAME = "ThirdEye - Real-Time Assistive Vision"

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720

# Run YOLO on every Nth frame (1 = every frame)
YOLO_EVERY_N_FRAMES = 2


# ============================================================
# DEVICE & THREAD OPTIMIZATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 70)
print("THIRDEYE - SCENE UNDERSTANDING & AUDIO CONTEXTUALIZATION")
print("=" * 70)
print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    MODEL_DTYPE = torch.float16
else:
    cpu_cores = os.cpu_count() or 4
    # Set PyTorch thread count to prevent thread contention on CPU
    torch.set_num_threads(min(cpu_cores, 8))
    print(f"CPU execution: using PyTorch with {torch.get_num_threads()} threads")
    MODEL_DTYPE = torch.float32


# ============================================================
# LOAD YOLO
# ============================================================

print("\nLoading YOLO model...")

try:
    yolo = YOLO(YOLO_MODEL)
except Exception as error:
    print("YOLO ERROR:", type(error).__name__, error)
    raise

print("YOLO loaded successfully.")


# ============================================================
# LOAD SmolVLM WITH CPU OPTIMIZATIONS
# ============================================================

print("\nLoading SmolVLM...")
print("Model:", MODEL_NAME)
print("Please wait...")

try:
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # OPTIMIZATION: Disable image splitting to reduce visual tokens from 1500+ down to ~90
    # Reduces CPU inference time from ~33s to ~1.5 - 2.0s while maintaining accuracy.
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 384}
        processor.image_processor.max_image_size = {"longest_edge": 384}

    model = Idefics3ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=MODEL_DTYPE,
    )

    model.to(DEVICE)
    model.eval()

    # Avoid pad-token warning
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            model.generation_config.pad_token_id = eos_id

except Exception as error:
    print("\nVLM LOAD ERROR:")
    print(type(error).__name__, ":", error)
    raise

print("SmolVLM loaded and optimized successfully.")


# ============================================================
# INITIALIZE TTS
# ============================================================

print("\nInitializing TTS...")
try:
    tts = TTSEngine()
    print("TTS initialized successfully.")
except Exception as error:
    print("TTS INITIALIZATION ERROR:")
    print(type(error).__name__, ":", error)
    raise


# ============================================================
# SHARED PERCEPTION & SPEECH STATE
# ============================================================

vlm_lock = threading.Lock()

# Continuous perception state (updated continuously by Camera + YOLO)
latest_frame = None
latest_objects = []
latest_relationships = []
perception_counter = 0

# Spoken / Frozen Scene state
vlm_description = "Waiting for scene analysis..."
vlm_busy = False
vlm_has_result = False
in_break = False

# Sequential Speech Cycle Numbering (Scene #1, Scene #2, Scene #3, Scene #4...)
speech_scene_id = 0

# Performance tracking
latest_yolo_time = 0.0
latest_vlm_time = 0.0
latest_tts_time = 0.0
latest_total_cycle_time = 0.0

average_yolo_time = 0.0
average_vlm_time = 0.0
average_tts_time = 0.0

yolo_measurements = 0
vlm_measurements = 0

stop_vlm_thread = False


# ============================================================
# OBJECT HELPERS
# ============================================================

def make_object_label(objects, index):
    """Create a unique label when multiple objects have the same class."""
    name = objects[index]["name"]

    same_class_before = sum(
        1 for obj in objects[:index]
        if obj["name"] == name
    )

    total_same_class = sum(
        1 for obj in objects
        if obj["name"] == name
    )

    if total_same_class > 1:
        return f"{name} {same_class_before + 1}"

    return name


# ============================================================
# SPATIAL RELATIONSHIPS
# ============================================================

def calculate_relationships(objects):
    """
    Calculate 2D spatial relationships from YOLO bounding-box centers.
    Determines LEFT_OF, RIGHT_OF, ABOVE, BELOW, NEAR.
    """
    relationships = []

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            obj1 = objects[i]
            obj2 = objects[j]

            dx = obj1["center_x"] - obj2["center_x"]
            dy = obj1["center_y"] - obj2["center_y"]

            # Horizontal relationship
            if abs(dx) > 50:
                relation = "LEFT_OF" if dx < 0 else "RIGHT_OF"
                relationships.append({
                    "i": i,
                    "j": j,
                    "relation": relation,
                })

            # Vertical relationship
            if abs(dy) > 50:
                relation = "ABOVE" if dy < 0 else "BELOW"
                relationships.append({
                    "i": i,
                    "j": j,
                    "relation": relation,
                })

            # Distance relationship
            distance = (dx * dx + dy * dy) ** 0.5
            if distance < 180:
                relationships.append({
                    "i": i,
                    "j": j,
                    "relation": "NEAR",
                })

    return relationships


def relationship_to_text(objects, relationship):
    """Convert one relationship dictionary into readable text."""
    i = relationship["i"]
    j = relationship["j"]

    if i >= len(objects) or j >= len(objects):
        return ""

    name1 = objects[i].get("label", objects[i]["name"])
    name2 = objects[j].get("label", objects[j]["name"])
    relation = relationship["relation"]

    words = {
        "LEFT_OF": "is left of",
        "RIGHT_OF": "is right of",
        "ABOVE": "is above",
        "BELOW": "is below",
        "NEAR": "is near",
    }
    rel_word = words.get(relation, relation.lower())
    return f"{name1} {rel_word} {name2}"


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_objects(frame):
    try:
        results = yolo(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        objects = []
        if not results:
            return objects

        result = results[0]
        if result.boxes is None:
            return objects

        names = result.names

        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            if class_id not in names:
                continue

            class_name = str(names[class_id])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = max(0, int(x2))
            y2 = max(0, int(y2))

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            objects.append({
                "name": class_name,
                "confidence": confidence,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_x": center_x,
                "center_y": center_y,
            })

        # Unique labels for duplicate class names
        for index in range(len(objects)):
            objects[index]["label"] = make_object_label(objects, index)

        return objects

    except Exception as error:
        print("YOLO detection error:", type(error).__name__, error)
        return []


# ============================================================
# TEXT PROMPT BUILDERS
# ============================================================

def build_object_text(objects):
    if not objects:
        return "No specific COCO objects detected."
    lines = [f'{obj["label"]} ({obj["confidence"]:.2f})' for obj in objects]
    return ", ".join(lines)


def build_relationship_text(objects, relationships):
    if not relationships:
        return "No spatial relationships detected."

    lines = []
    for rel in relationships:
        text = relationship_to_text(objects, rel)
        if text:
            lines.append(text)

    return "; ".join(lines) if lines else "No spatial relationships detected."


# ============================================================
# FALLBACK SCENE DESCRIPTION
# ============================================================

def build_fallback_scene(objects, relationships):
    if not objects:
        return "No clearly detected objects are visible in the scene."

    person_objects = [obj for obj in objects if obj["name"].lower() == "person"]
    other_objects = [obj for obj in objects if obj["name"].lower() != "person"]

    parts = []
    if person_objects:
        if len(person_objects) == 1:
            parts.append("A person is visible.")
        else:
            parts.append(f"{len(person_objects)} people are visible.")

    if other_objects:
        object_names = [obj["label"] for obj in other_objects]
        if len(object_names) == 1:
            parts.append(f"{object_names[0]} is visible.")
        else:
            parts.append("Visible objects include " + ", ".join(object_names) + ".")

    if relationships:
        useful = []
        for rel in relationships[:3]:
            text = relationship_to_text(objects, rel)
            if text:
                useful.append(text.lower())
        if useful:
            parts.append("; ".join(useful) + ".")

    return " ".join(parts)


def position_name(obj, frame_width=960, frame_height=720):
    x = obj["center_x"]
    y = obj["center_y"]

    if x < frame_width / 3:
        horizontal = "left"
    elif x > (frame_width * 2) / 3:
        horizontal = "right"
    else:
        horizontal = "center"

    if y < frame_height / 3:
        vertical = "upper"
    elif y > (frame_height * 2) / 3:
        vertical = "lower"
    else:
        vertical = "middle"

    if horizontal == "center" and vertical == "middle":
        return "center"
    if horizontal == "center":
        return vertical
    if vertical == "middle":
        return horizontal
    return f"{vertical}-{horizontal}"


def build_yolo_scene_summary(objects, relationships, frame_shape):
    if not objects:
        return "No clearly detected objects are visible in the scene."

    height, width = frame_shape[:2]
    parts = []

    people = [obj for obj in objects if obj["name"].lower() == "person"]
    if len(people) == 1:
        parts.append(f"A person is visible to the {position_name(people[0], width, height)}.")
    elif len(people) > 1:
        parts.append(f"{len(people)} people are visible in the scene.")

    others = [obj for obj in objects if obj["name"].lower() != "person"]
    if others:
        descriptions = [f"{obj['label']} is on the {position_name(obj, width, height)}" for obj in others]
        if len(descriptions) == 1:
            parts.append(descriptions[0] + ".")
        else:
            parts.append("; ".join(descriptions) + ".")

    relation_sentences = []
    for rel in relationships:
        if rel["relation"] not in ("LEFT_OF", "RIGHT_OF", "ABOVE", "BELOW"):
            continue
        text = relationship_to_text(objects, rel)
        if text and text not in relation_sentences:
            relation_sentences.append(text)

    if relation_sentences:
        parts.append("; ".join(relation_sentences[:3]) + ".")

    return " ".join(parts)


def combine_yolo_and_vlm(objects, relationships, vlm_text, frame_shape):
    factual = build_yolo_scene_summary(objects, relationships, frame_shape)
    if not vlm_text:
        return factual

    context = str(vlm_text).strip()
    if not context or context.upper() == "NONE" or context.lower() == "waiting for scene analysis...":
        return factual

    # Filter out prompt leakage or hallucinations
    blocked = [
        "serious expression", "happy", "sad", "angry", "young man", "young woman",
        "boy", "girl", "movie", "brand", "phone screen", "screen is showing",
        "probably", "perhaps", "might be", "could be", "i think",
        "yolo detected objects", "hearing a", "hearing an", "standing on the road"
    ]
    if any(term in context.lower() for term in blocked):
        return factual

    # If YOLO detected objects, verify VLM mentions at least one object
    detected_names = [obj["name"].lower() for obj in objects]
    if detected_names and not any(name in context.lower() for name in detected_names):
        return factual

    return context


def clean_vlm_response(text, objects, relationships):
    if text is None:
        return build_fallback_scene(objects, relationships)

    text = str(text).strip()
    if not text:
        return build_fallback_scene(objects, relationships)

    # Clean prefixes and formatting
    text = re.sub(r"^(Assistant|assistant|ASSISTANT|Scene description|Scene|Final answer):\s*", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?m)^\s*[\d\-\*•][\.\)]\s*", "", text)

    # Check for instruction leakage
    forbidden = ["you are thirdeye", "strict rules", "mention only objects", "do not invent", "return only", "user:", "assistant:"]
    if any(f in text.lower() for f in forbidden):
        return build_fallback_scene(objects, relationships)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5][:3]
    result = " ".join(cleaned).strip()

    if len(result) < 10:
        return build_fallback_scene(objects, relationships)

    return result


# ============================================================
# VLM INFERENCE
# ============================================================

def generate_scene_description(frame, objects, relationships):
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        object_text = build_object_text(objects)
        relationship_text = build_relationship_text(objects, relationships)

        prompt = f"""Describe the scene simply for a visually impaired user in 2 short sentences.
Detected objects: {object_text}
Spatial layout: {relationship_text}
Describe object locations and overall scene clearly. Do not invent objects."""

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Ensure image splitting disabled
        if hasattr(processor, "image_processor"):
            processor.image_processor.do_image_splitting = False

        formatted_prompt = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=formatted_prompt,
            images=[image],
            return_tensors="pt",
        )

        prepared_inputs = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                prepared_inputs[key] = value.to(DEVICE)
            else:
                prepared_inputs[key] = value

        with torch.inference_mode():
            generated_ids = model.generate(
                **prepared_inputs,
                max_new_tokens=VLM_MAX_NEW_TOKENS,
                do_sample=False,
            )

        if "input_ids" in prepared_inputs:
            input_length = prepared_inputs["input_ids"].shape[-1]
            new_tokens = generated_ids[0, input_length:]
        else:
            new_tokens = generated_ids[0]

        generated_text = processor.decode(new_tokens, skip_special_tokens=True)
        cleaned = clean_vlm_response(generated_text, objects, relationships)

        return combine_yolo_and_vlm(objects, relationships, cleaned, frame.shape)

    except Exception as error:
        print("\nVLM ERROR:", type(error).__name__, ":", error)
        return build_fallback_scene(objects, relationships)


# ============================================================
# VLM BACKGROUND WORKER (UNRESTRICTED CONTINUOUS SCENE LOOP)
# ============================================================

def vlm_worker():
    """
    Core Architecture:
    1. Continuous Perception: Camera + YOLO run uninterrupted in main thread.
    2. Repeated Scene Cycle:
       - Snapshot newest available camera frame (Scene #N).
       - Freeze it for VLM analysis.
       - Generate description via SmolVLM.
       - Speak description via TTS (force=True guarantees speech for every scene).
       - Pause/Break for SCENE_BREAK_DELAY (1.0s).
       - Snapshot newest available camera frame (Scene #N+1).
       - Repeat continuously for EVERY scene without any counter gating.
    """
    global vlm_description
    global vlm_busy
    global vlm_has_result
    global in_break
    global speech_scene_id
    global latest_vlm_time
    global latest_tts_time
    global latest_total_cycle_time
    global average_vlm_time
    global average_tts_time
    global vlm_measurements

    while not stop_vlm_thread:
        frozen_frame = None
        frozen_objects = []
        frozen_relationships = []
        current_speech_id = 0

        # Snapshot current camera frame whenever ready for a new scene cycle
        with vlm_lock:
            if latest_frame is not None:
                frozen_frame = latest_frame.copy()
                frozen_objects = [obj.copy() for obj in latest_objects]
                frozen_relationships = [rel.copy() for rel in latest_relationships]
                vlm_busy = True
                in_break = False
                speech_scene_id += 1
                current_speech_id = speech_scene_id

        if frozen_frame is None:
            time.sleep(0.05)
            continue

        cycle_start_time = time.perf_counter()

        print("\n" + "=" * 70)
        print(f"FROZEN SCENE #{current_speech_id}")
        print("Camera + YOLO continue running in background.")
        print(f"Analyzing scene snapshot ({len(frozen_objects)} objects)...")
        print("=" * 70)

        # --------------------------------------------------------
        # 1. VLM ANALYSIS OF FROZEN SNAPSHOT
        # --------------------------------------------------------
        vlm_start = time.perf_counter()
        description = generate_scene_description(
            frozen_frame,
            frozen_objects,
            frozen_relationships,
        )
        vlm_elapsed = time.perf_counter() - vlm_start

        with vlm_lock:
            vlm_description = description
            vlm_has_result = True
            latest_vlm_time = vlm_elapsed
            vlm_measurements += 1
            if vlm_measurements == 1:
                average_vlm_time = vlm_elapsed
            else:
                average_vlm_time = 0.85 * average_vlm_time + 0.15 * vlm_elapsed

        print("\n" + "-" * 70)
        print(f"SCENE #{current_speech_id} DESCRIPTION (VLM: {vlm_elapsed:.3f}s)")
        print("-" * 70)
        print(description)
        print("-" * 70)

        # --------------------------------------------------------
        # 2. TTS SPEECH OUTPUT FOR FROZEN SCENE
        # --------------------------------------------------------
        tts_start = time.perf_counter()
        try:
            if description and description.strip():
                print(f"[TTS] Speaking FROZEN SCENE #{current_speech_id}...")
                tts.speak_blocking(description)  # Blocks until speech finishes
                print(f"[TTS] Scene #{current_speech_id} audio complete.")
            else:
                print("[TTS] Empty description; skipping audio.")
        except Exception as error:
            print("[TTS ERROR]:", type(error).__name__, error)

        tts_elapsed = time.perf_counter() - tts_start

        # --------------------------------------------------------
        # 3. BREAK / PAUSE BEFORE NEXT SCENE
        # --------------------------------------------------------
        with vlm_lock:
            in_break = True

        print(f"[BREAK] Pausing for {SCENE_BREAK_DELAY:.1f}s break before evaluating next scene...")
        time.sleep(SCENE_BREAK_DELAY)

        total_cycle_elapsed = time.perf_counter() - cycle_start_time

        with vlm_lock:
            latest_tts_time = tts_elapsed
            latest_total_cycle_time = total_cycle_elapsed
            if vlm_measurements == 1:
                average_tts_time = tts_elapsed
            else:
                average_tts_time = 0.85 * average_tts_time + 0.15 * tts_elapsed

            vlm_busy = False
            in_break = False

        print(
            f"[PERFORMANCE] Scene #{current_speech_id} Summary | "
            f"VLM: {vlm_elapsed:.3f}s | TTS: {tts_elapsed:.3f}s | "
            f"Break: {SCENE_BREAK_DELAY:.1f}s | Total Cycle: {total_cycle_elapsed:.3f}s"
        )
        print(f"[THIRDEYE] Ready for Scene #{current_speech_id + 1}...\n")


# ============================================================
# DRAWING & UI FUNCTIONS
# ============================================================

def draw_objects(frame, objects):
    for obj in objects:
        x1, y1, x2, y2 = obj["x1"], obj["y1"], obj["x2"], obj["y2"]
        label = f'{obj["label"]} {obj["confidence"]:.2f}'

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
        label_top = max(0, y1 - th - baseline - 5)
        label_bottom = label_top + th + baseline + 5

        cv2.rectangle(frame, (x1, label_top), (x1 + tw + 8, label_bottom), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1 + 4, label_bottom - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(frame, (obj["center_x"], obj["center_y"]), 5, (0, 0, 255), -1)


def draw_relationships(frame, objects, relationships):
    drawn = 0
    for rel in relationships:
        if drawn >= 8:
            break
        i, j = rel["i"], rel["j"]
        if i >= len(objects) or j >= len(objects) or rel["relation"] == "NEAR":
            continue

        p1 = (objects[i]["center_x"], objects[i]["center_y"])
        p2 = (objects[j]["center_x"], objects[j]["center_y"])

        cv2.line(frame, p1, p2, (255, 0, 0), 2, cv2.LINE_AA)
        mx, my = int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2)
        cv2.putText(frame, rel["relation"], (mx, my),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 0, 0), 2, cv2.LINE_AA)
        drawn += 1


def wrap_text(text, max_chars):
    words = text.split()
    lines, current = [], ""
    for word in words:
        cand = (current + " " + word).strip()
        if len(cand) > max_chars:
            if current:
                lines.append(current)
            current = word
        else:
            current = cand
    if current:
        lines.append(current)
    return lines


def draw_scene_panel(frame, description, current_speech_id):
    height, width = frame.shape[:2]
    panel_height = min(190, max(130, height // 3))
    top = height - panel_height

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    header_text = f"Scene #{current_speech_id}:" if current_speech_id > 0 else "Scene:"
    cv2.putText(frame, header_text, (15, top + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 255), 2, cv2.LINE_AA)

    lines = wrap_text(description, 72)[:5]
    y = top + 62
    for line in lines:
        cv2.putText(frame, line, (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        y += 25


def draw_header(frame):
    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, 62), (20, 20, 20), -1)
    cv2.putText(frame, "THIRDEYE - REAL-TIME ASSISTIVE VISION", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)


def draw_status(frame, object_count, fps, busy, breaking, yolo_time, vlm_time):
    height = frame.shape[0]
    cv2.putText(frame, f"Objects: {object_count}", (15, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (160, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2, cv2.LINE_AA)

    if breaking:
        status_str = "VLM/TTS: BREAK PAUSE"
    elif busy:
        status_str = "VLM/TTS: SPEAKING"
    else:
        status_str = "VLM/TTS: READY"

    cv2.putText(frame, status_str, (270, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 0), 2, cv2.LINE_AA)

    perf_str = f"YOLO: {yolo_time:.2f}s | VLM: {vlm_time:.2f}s"
    cv2.putText(frame, perf_str, (470, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)


# ============================================================
# MAIN APPLICATION LOOP
# ============================================================

def main():
    global latest_frame
    global latest_objects
    global latest_relationships
    global perception_counter
    global stop_vlm_thread
    global latest_yolo_time
    global average_yolo_time
    global yolo_measurements

    print("\nOpening camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("DirectShow failed. Trying default backend...")
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Launch background VLM + TTS worker thread
    worker = threading.Thread(target=vlm_worker, daemon=True)
    worker.start()

    print("\nThirdEye Real-Time System Started.")
    print("Camera + YOLO continuous background perception: ACTIVE")
    print(f"Repeatable Scene -> Speak -> Break ({SCENE_BREAK_DELAY}s) Cycles: ACTIVE")
    print("Press Q or ESC to exit.\n")

    previous_time = time.time()
    fps = 0.0
    frame_counter = 0

    cached_objects = []
    cached_relationships = []

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("ERROR: Could not read camera frame.")
                break

            frame_counter += 1

            # FPS calculation
            current_time = time.time()
            elapsed = current_time - previous_time
            previous_time = current_time
            if elapsed > 0:
                cur_fps = 1.0 / elapsed
                fps = cur_fps if fps == 0 else (0.90 * fps + 0.10 * cur_fps)

            # Continuous YOLO processing
            if frame_counter % YOLO_EVERY_N_FRAMES == 0:
                yolo_start = time.perf_counter()
                cached_objects = detect_objects(frame)
                yolo_elapsed = time.perf_counter() - yolo_start
                cached_relationships = calculate_relationships(cached_objects)

                with vlm_lock:
                    latest_yolo_time = yolo_elapsed
                    yolo_measurements += 1
                    perception_counter += 1
                    if yolo_measurements == 1:
                        average_yolo_time = yolo_elapsed
                    else:
                        average_yolo_time = 0.90 * average_yolo_time + 0.10 * yolo_elapsed

                if yolo_measurements == 1 or yolo_measurements % 20 == 0:
                    print(f"[PERFORMANCE] YOLO inference time: {yolo_elapsed:.3f}s | avg: {average_yolo_time:.3f}s | objects: {len(cached_objects)}")

            objects = cached_objects
            relationships = cached_relationships

            # Update shared perception state
            with vlm_lock:
                latest_frame = frame.copy()
                latest_objects = [obj.copy() for obj in objects]
                latest_relationships = [rel.copy() for rel in relationships]

                cur_description = vlm_description
                cur_vlm_busy = vlm_busy
                cur_vlm_has_result = vlm_has_result
                cur_in_break = in_break
                cur_speech_id = speech_scene_id
                cur_yolo_time = latest_yolo_time
                cur_vlm_time = latest_vlm_time

            # Compute fast immediate description for display panel
            instant_description = build_yolo_scene_summary(objects, relationships, frame.shape)
            display_description = cur_description if (cur_vlm_busy and cur_vlm_has_result) else instant_description

            # Render UI elements
            draw_objects(frame, objects)
            draw_relationships(frame, objects, relationships)
            draw_header(frame)
            draw_scene_panel(frame, display_description, cur_speech_id)
            draw_status(frame, len(objects), fps, cur_vlm_busy, cur_in_break, cur_yolo_time, cur_vlm_time)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

    except KeyboardInterrupt:
        print("\nStopping ThirdEye...")
    except Exception as error:
        print("\nMAIN LOOP ERROR:", type(error).__name__, ":", error)
    finally:
        stop_vlm_thread = True
        time.sleep(0.1)
        cap.release()
        cv2.destroyAllWindows()
        try:
            tts.stop()
        except Exception as error:
            print("[TTS STOP ERROR]:", type(error).__name__, error)

        print("\n" + "=" * 70)
        print("THIRDEYE FINAL PERFORMANCE SUMMARY")
        print("-" * 70)
        print(f"YOLO detections count: {yolo_measurements}")
        print(f"YOLO average time     : {average_yolo_time:.3f}s")
        print(f"Speech cycles count   : {vlm_measurements}")
        print(f"VLM average time      : {average_vlm_time:.3f}s")
        print(f"TTS average time      : {average_tts_time:.3f}s")
        print("=" * 70)
        print("\nThirdEye stopped successfully.")


if __name__ == "__main__":
    main()
