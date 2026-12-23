import cv2
import time
import threading
import re
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import AutoProcessor, Idefics3ForConditionalGeneration


# ============================================================
# THIRDEYE - COMBINED SCENE
# YOLO + SPATIAL RELATIONSHIPS + SmolVLM
# ============================================================

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
YOLO_MODEL = "yolo11n.pt"

CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.35

# VLM runs in a background thread so the camera remains responsive.
VLM_INTERVAL = 3.0
VLM_MAX_NEW_TOKENS = 10

WINDOW_NAME = "ThirdEye - Combined Scene"

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720

# Small VLM input for faster CPU inference.
# YOLO still runs on the full camera frame.
VLM_IMAGE_WIDTH = 224
VLM_IMAGE_HEIGHT = 224

# Run YOLO on every Nth frame. 1 = every frame.
YOLO_EVERY_N_FRAMES = 2


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 70)
print("THIRDEYE - COMBINED SCENE")
print("=" * 70)
print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    MODEL_DTYPE = torch.float16
else:
    print("GPU: CPU only")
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
# LOAD SmolVLM
# ============================================================

print("\nLoading SmolVLM...")
print("Model:", MODEL_NAME)
print("Please wait...")

try:
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    model = Idefics3ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=MODEL_DTYPE,
    )

    model.to(DEVICE)
    model.eval()

    # Avoid the invalid pad-token warning seen with some Transformers
    # configurations.
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            model.generation_config.pad_token_id = eos_id

except Exception as error:
    print("\nVLM LOAD ERROR:")
    print(type(error).__name__, ":", error)
    raise

print("SmolVLM loaded successfully.")


# ============================================================
# SHARED DATA
# ============================================================

vlm_lock = threading.Lock()

latest_frame = None
latest_objects = []
latest_relationships = []

vlm_description = "Waiting for scene analysis..."
vlm_busy = False
vlm_has_result = False
last_vlm_time = 0.0

# VLM performance / scheduling state.
latest_vlm_time = 0.0
min_vlm_time = 0.0
max_vlm_time = 0.0
average_vlm_time = 0.0
vlm_measurements = 0

# Performance measurements.
latest_yolo_time = 0.0
latest_vlm_time = 0.0
average_yolo_time = 0.0
average_vlm_time = 0.0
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
    Calculate simple 2D relationships from YOLO bounding-box centers.

    Each relationship contains object indexes. This is important because
    two detections can have the same class name, such as suitcase + suitcase.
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
                if dx < 0:
                    relation = "LEFT_OF"
                else:
                    relation = "RIGHT_OF"

                relationships.append({
                    "i": i,
                    "j": j,
                    "relation": relation,
                })

            # Vertical relationship
            if abs(dy) > 50:
                if dy < 0:
                    relation = "ABOVE"
                else:
                    relation = "BELOW"

                relationships.append({
                    "i": i,
                    "j": j,
                    "relation": relation,
                })

            # Near relationship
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

    return f"{name1} is {relation} {name2}"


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

        # Give duplicate classes unique display labels.
        for index in range(len(objects)):
            objects[index]["label"] = make_object_label(
                objects,
                index,
            )

        return objects

    except Exception as error:
        print(
            "YOLO detection error:",
            type(error).__name__,
            error,
        )
        return []


# ============================================================
# TEXT FOR VLM
# ============================================================

def build_object_text(objects):
    if not objects:
        return "No YOLO objects were detected."

    lines = []

    for obj in objects:
        lines.append(
            f'{obj["label"]} ({obj["confidence"]:.2f})'
        )

    return ", ".join(lines)


def build_relationship_text(objects, relationships):
    if not relationships:
        return "No clear spatial relationships were detected."

    lines = []

    for relationship in relationships:
        text = relationship_to_text(
            objects,
            relationship,
        )

        if text:
            lines.append(text)

    if not lines:
        return "No clear spatial relationships were detected."

    return "; ".join(lines)


# ============================================================
# FALLBACK SCENE DESCRIPTION
# ============================================================

def build_fallback_scene(objects, relationships):
    """
    Safe fallback when VLM output is empty or unusable.
    This description is generated only from YOLO + geometry.
    """

    if not objects:
        return "No clearly detected objects are visible in the current scene."

    person_objects = [
        obj for obj in objects
        if obj["name"].lower() == "person"
    ]

    other_objects = [
        obj for obj in objects
        if obj["name"].lower() != "person"
    ]

    parts = []

    if person_objects:
        if len(person_objects) == 1:
            parts.append("A person is visible in the scene.")
        else:
            parts.append(
                f"{len(person_objects)} people are visible in the scene."
            )

    if other_objects:
        object_names = [
            obj["label"]
            for obj in other_objects
        ]

        if len(object_names) == 1:
            parts.append(
                f"{object_names[0]} is also visible."
            )
        else:
            parts.append(
                "Visible objects include "
                + ", ".join(object_names)
                + "."
            )

    if relationships:
        useful = []

        for relationship in relationships[:3]:
            text = relationship_to_text(
                objects,
                relationship,
            )

            if text:
                useful.append(text.lower())

        if useful:
            parts.append(
                "Spatially, " + "; ".join(useful) + "."
            )

    return " ".join(parts)


# ============================================================
# YOLO-FIRST FINAL SCENE SUMMARY
# ============================================================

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
    """Build the factual part of the final description from YOLO + geometry."""
    if not objects:
        return "No clearly detected objects are visible in the current scene."

    height, width = frame_shape[:2]

    # Count classes for natural wording.
    counts = {}
    for obj in objects:
        counts[obj["name"]] = counts.get(obj["name"], 0) + 1

    parts = []

    # Main people first.
    people = [obj for obj in objects if obj["name"].lower() == "person"]
    if len(people) == 1:
        parts.append(f"A person is visible near the {position_name(people[0], width, height)} of the scene.")
    elif len(people) > 1:
        parts.append(f"{len(people)} people are visible in the scene.")

    # Other detected objects.
    others = [obj for obj in objects if obj["name"].lower() != "person"]
    if others:
        descriptions = []
        for obj in others:
            label = obj["label"]
            pos = position_name(obj, width, height)
            descriptions.append(f"{label} is visible near the {pos}")

        if len(descriptions) == 1:
            parts.append(descriptions[0] + ".")
        else:
            parts.append("; ".join(descriptions) + ".")

    # Add only useful directional relationships.
    relation_sentences = []
    for rel in relationships:
        if rel["relation"] not in ("LEFT_OF", "RIGHT_OF", "ABOVE", "BELOW"):
            continue

        i = rel["i"]
        j = rel["j"]
        if i >= len(objects) or j >= len(objects):
            continue

        a = objects[i]["label"]
        b = objects[j]["label"]
        relation = rel["relation"]
        words = {
            "LEFT_OF": "is left of",
            "RIGHT_OF": "is right of",
            "ABOVE": "is above",
            "BELOW": "is below",
        }
        sentence = f"{a} {words[relation]} {b}"
        if sentence not in relation_sentences:
            relation_sentences.append(sentence)

    if relation_sentences:
        parts.append("Spatially, " + "; ".join(relation_sentences[:3]) + ".")

    return " ".join(parts)


def combine_yolo_and_vlm(objects, relationships, vlm_text, frame_shape):
    """YOLO/geometry is factual source; VLM contributes only safe visual context."""
    factual = build_yolo_scene_summary(objects, relationships, frame_shape)

    if not vlm_text:
        return factual

    context = str(vlm_text).strip()
    if context.upper() == "NONE":
        return factual
    if not context or context.lower() == "waiting for scene analysis...":
        return factual

    # Do not let the small VLM override detected objects or make identity/emotion guesses.
    blocked = [
        "serious expression", "happy", "sad", "angry", "young man",
        "young woman", "boy", "girl", "man", "woman", "movie",
        "brand", "phone screen", "screen is showing", "probably",
        "perhaps", "might be", "could be", "i think",
    ]
    low = context.lower()
    if any(term in low for term in blocked):
        return factual

    # Keep VLM as a short second sentence.
    sentences = re.split(r"(?<=[.!?])\s+", context)
    safe = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        low_sentence = sentence.lower()
        if any(term in low_sentence for term in blocked):
            continue
        safe.append(sentence)
        if len(safe) >= 1:
            break

    if safe:
        candidate = safe[0].strip()

        # Avoid adding VLM text that simply repeats the grounded scene.
        candidate_low = candidate.lower()
        factual_low = factual.lower()

        repeated_terms = 0
        for term in ("person", "cell phone", "phone", "cake", "chair",
                     "bottle", "laptop", "book", "door", "stairs"):
            if term in candidate_low and term in factual_low:
                repeated_terms += 1

        if repeated_terms >= 2:
            return factual

        return factual + " " + candidate

    return factual


# ============================================================
# CLEAN VLM RESPONSE
# ============================================================

def clean_vlm_response(text, objects, relationships):
    """
    Clean model output.

    The model sometimes repeats the prompt or returns numbered answers.
    This function removes obvious instruction leakage without trying to
    invent missing visual information.
    """

    if text is None:
        return build_fallback_scene(
            objects,
            relationships,
        )

    text = str(text).strip()

    if not text:
        return build_fallback_scene(
            objects,
            relationships,
        )

    # Remove common chat prefixes.
    prefixes = [
        "Assistant:",
        "assistant:",
        "ASSISTANT:",
        "Scene description:",
        "Scene:",
        "Final answer:",
        "Final Answer:",
    ]

    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    # Remove obvious special tokens.
    text = re.sub(
        r"<[^>]+>",
        " ",
        text,
    )

    # Remove numbered/bullet formatting.
    text = re.sub(
        r"(?m)^\s*\d+[\.\)]\s*",
        "",
        text,
    )

    text = re.sub(
        r"(?m)^\s*[-*•]\s*",
        "",
        text,
    )

    # Prompt leakage / instruction leakage.
    forbidden_phrases = [
        "you are thirdeye",
        "you are the scene understanding module",
        "visual scene understanding module",
        "strict rules",
        "mention only objects",
        "do not invent",
        "do not mention",
        "return only",
        "write one short paragraph",
        "camera image as the primary source",
        "yolo detected these objects",
        "detected spatial relationships",
        "now describe the current camera image",
        "yolo does not detect",
        "yolo cannot detect",
        "you cannot",
        "you have not been able to",
        "your job is",
        "your task is",
        "your role is",
        "my task is",
        "my role is",
        "the image does not contain",
        "the image contains no",
        "user:",
        "assistant:",
    ]

    lower_text = text.lower()

    strong_leakage = [
        "no, you cannot",
        "you cannot name",
        "you cannot add",
        "you cannot remove",
        "you cannot guess",
        "you have not been able to identify",
        "you have not been able to",
        "yolo does not detect",
        "yolo cannot detect",
        "the visual component of thirdeye",
        "the visual component of third eye",
        "my task is",
        "my role is",
    ]

    if any(
        phrase in lower_text
        for phrase in forbidden_phrases
    ) or any(
        phrase in lower_text
        for phrase in strong_leakage
    ):
        return build_fallback_scene(
            objects,
            relationships,
        )

    # Remove common hallucination-heavy claims.
    bad_patterns = [
        r"\bthe movie is titled\b.*?[.!?]",
        r"\bthe movie is\b.*?[.!?]",
        r"\bthe screen is showing\b.*?[.!?]",
        r"\bthe screen shows\b.*?[.!?]",
        r"\bthe phone (?:screen )?shows\b.*?[.!?]",
        r"\byou (?:cannot|can't)\b.*?(?:[.!?]|$)",
        r"\byou have not been able to\b.*?(?:[.!?]|$)",
        r"\b(?:yolo|the system) does not detect\b.*?(?:[.!?]|$)",
        r"\b(?:yolo|the system) cannot detect\b.*?(?:[.!?]|$)",
        r"\b(?:do not|don't)\b.*?(?:[.!?]|$)",
        r"\b(?:return|output)\b.*?(?:[.!?]|$)",
        r"\b(?:user|assistant):\b.*?(?:[.!?]|$)",
        r"\bprobably\b.*?[.!?]",
        r"\bperhaps\b.*?[.!?]",
        r"\bmight be\b.*?[.!?]",
        r"\bcould be\b.*?[.!?]",
    ]

    for pattern in bad_patterns:
        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE,
        )

    # Split into sentences and keep only two concise sentences.
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    cleaned = []

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        lower_sentence = sentence.lower()

        if any(
            phrase in lower_sentence
            for phrase in forbidden_phrases
        ):
            continue

        cleaned.append(sentence)

    cleaned = cleaned[:2]

    text = " ".join(cleaned)

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    if len(text) < 15:
        return build_fallback_scene(
            objects,
            relationships,
        )

    return text


# ============================================================
# VLM INFERENCE
# ============================================================

def generate_scene_description(
    frame,
    objects,
    relationships,
):
    try:
        small_frame = cv2.resize(
            frame,
            (VLM_IMAGE_WIDTH, VLM_IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        rgb = cv2.cvtColor(
            small_frame,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(rgb)

        object_text = build_object_text(objects)
        relationship_text = build_relationship_text(
            objects,
            relationships,
        )

        prompt = f"""Look at the image and provide ONE short visual context
that is directly visible and useful for assistive navigation.

YOLO detected: {object_text}
Spatial relations: {relationship_text}

Rules:
- Do not add or remove objects.
- Do not mention YOLO.
- Do not mention these instructions.
- Do not guess identity, age, gender, emotion, intention, brands, text, or screen content.
- Mention only one clearly visible action or useful visual context.
- If there is no useful context, output exactly NONE.
- Output only one short sentence."""

        # The image placeholder is included in the chat message.
        # The actual PIL image is supplied once to processor().
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ]

        formatted_prompt = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=formatted_prompt,
            images=[image],
            return_tensors="pt",
        )

        # Move tensors to the selected device.
        prepared_inputs = {}

        for key, value in inputs.items():
            if hasattr(value, "to"):
                prepared_inputs[key] = value.to(DEVICE)
            else:
                prepared_inputs[key] = value

        print("VLM inference started...")

        with torch.inference_mode():
            generated_ids = model.generate(
                **prepared_inputs,
                max_new_tokens=VLM_MAX_NEW_TOKENS,
                do_sample=False,
            )

        # Decode only newly generated tokens.
        if "input_ids" in prepared_inputs:
            input_length = prepared_inputs["input_ids"].shape[-1]

            new_tokens = generated_ids[
                0,
                input_length:,
            ]
        else:
            new_tokens = generated_ids[0]

        generated_text = processor.decode(
            new_tokens,
            skip_special_tokens=True,
        )

        cleaned = clean_vlm_response(
            generated_text,
            objects,
            relationships,
        )

        # The final answer is always grounded in YOLO + geometry.
        return combine_yolo_and_vlm(
            objects,
            relationships,
            cleaned,
            frame.shape,
        )

    except Exception as error:
        print("\nVLM ERROR:")
        print(
            type(error).__name__,
            ":",
            error,
        )

        return build_fallback_scene(
            objects,
            relationships,
        )


# ============================================================
# VLM BACKGROUND WORKER
# ============================================================

def vlm_worker():
    global latest_frame
    global latest_objects
    global latest_relationships
    global vlm_description
    global vlm_busy
    global vlm_has_result
    global last_vlm_time
    global latest_vlm_time
    global min_vlm_time
    global max_vlm_time
    global average_vlm_time
    global vlm_measurements
    global latest_vlm_time
    global average_vlm_time
    global vlm_measurements

    while not stop_vlm_thread:

        current_time = time.time()

        # Never queue overlapping VLM work. A slow CPU inference must finish
        # before another analysis is allowed to start.
        with vlm_lock:
            worker_busy = vlm_busy

        if worker_busy:
            time.sleep(0.05)
            continue

        # Wait until the requested analysis interval has elapsed.
        if current_time - last_vlm_time < VLM_INTERVAL:
            time.sleep(0.05)
            continue

        # Copy the latest camera data.
        with vlm_lock:
            if latest_frame is None:
                time.sleep(0.05)
                continue

            frame_copy = latest_frame.copy()

            objects_copy = [
                obj.copy()
                for obj in latest_objects
            ]

            relationships_copy = list(
                latest_relationships
            )

            vlm_busy = True

        print("\n" + "=" * 70)
        print("Analyzing current camera frame...")
        print("Running ThirdEye VLM...")
        print("=" * 70)

        # Measure actual VLM analysis time.
        vlm_start = time.perf_counter()

        description = generate_scene_description(
            frame_copy,
            objects_copy,
            relationships_copy,
        )

        vlm_elapsed = time.perf_counter() - vlm_start

        with vlm_lock:
            vlm_description = description
            vlm_has_result = True
            vlm_busy = False
            last_vlm_time = time.time()

            latest_vlm_time = vlm_elapsed
            vlm_measurements += 1

            if vlm_measurements == 1:
                min_vlm_time = vlm_elapsed
                max_vlm_time = vlm_elapsed
                average_vlm_time = vlm_elapsed
            else:
                min_vlm_time = min(min_vlm_time, vlm_elapsed)
                max_vlm_time = max(max_vlm_time, vlm_elapsed)
                average_vlm_time = (
                    0.90 * average_vlm_time
                    + 0.10 * vlm_elapsed
                )

            latest_vlm_time = vlm_elapsed
            vlm_measurements += 1
            if vlm_measurements == 1:
                average_vlm_time = vlm_elapsed
            else:
                average_vlm_time = (
                    0.90 * average_vlm_time
                    + 0.10 * vlm_elapsed
                )

        print(
            f"[PERFORMANCE] VLM inference: {vlm_elapsed:.3f}s | "
            f"avg: {average_vlm_time:.3f}s | "
            f"min: {min_vlm_time:.3f}s | "
            f"max: {max_vlm_time:.3f}s"
        )

        print("\nTHIRDEYE SCENE DESCRIPTION")
        print("-" * 70)
        print(description)
        print("-" * 70)


# ============================================================
# DRAW OBJECTS
# ============================================================

def draw_objects(frame, objects):
    for obj in objects:
        x1 = obj["x1"]
        y1 = obj["y1"]
        x2 = obj["x2"]
        y2 = obj["y2"]

        label = (
            f'{obj["label"]} '
            f'{obj["confidence"]:.2f}'
        )

        # Green detection box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        (
            text_width,
            text_height,
        ), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            2,
        )

        # Put the label above the box when possible.
        label_top = y1 - text_height - baseline - 5

        if label_top < 0:
            label_top = y1

        label_bottom = label_top + text_height + baseline + 5

        # Label background.
        cv2.rectangle(
            frame,
            (
                x1,
                label_top,
            ),
            (
                x1 + text_width + 8,
                label_bottom,
            ),
            (0, 255, 0),
            -1,
        )

        cv2.putText(
            frame,
            label,
            (
                x1 + 4,
                label_bottom - baseline - 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        # Center point.
        cv2.circle(
            frame,
            (
                obj["center_x"],
                obj["center_y"],
            ),
            5,
            (0, 0, 255),
            -1,
        )


# ============================================================
# DRAW RELATIONSHIPS
# ============================================================

def draw_relationships(
    frame,
    objects,
    relationships,
):
    drawn = 0

    for relationship in relationships:
        if drawn >= 8:
            break

        i = relationship["i"]
        j = relationship["j"]

        if i >= len(objects) or j >= len(objects):
            continue

        if relationship["relation"] == "NEAR":
            continue

        obj1 = objects[i]
        obj2 = objects[j]

        p1 = (
            obj1["center_x"],
            obj1["center_y"],
        )

        p2 = (
            obj2["center_x"],
            obj2["center_y"],
        )

        # Blue line between related objects.
        cv2.line(
            frame,
            p1,
            p2,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

        relation_name = relationship["relation"]

        middle_x = int(
            (p1[0] + p2[0]) / 2
        )

        middle_y = int(
            (p1[1] + p2[1]) / 2
        )

        # Small blue text.
        cv2.putText(
            frame,
            relation_name,
            (
                middle_x,
                middle_y,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

        drawn += 1


# ============================================================
# TEXT WRAPPING
# ============================================================

def wrap_text(text, max_chars):
    words = text.split()

    lines = []
    current = ""

    for word in words:
        candidate = (
            current + " " + word
        ).strip()

        if len(candidate) > max_chars:
            if current:
                lines.append(current)

            current = word
        else:
            current = candidate

    if current:
        lines.append(current)

    return lines


# ============================================================
# DRAW SCENE PANEL
# ============================================================

def draw_scene_panel(
    frame,
    description,
):
    height, width = frame.shape[:2]

    panel_height = min(
        190,
        max(130, height // 3),
    )

    top = height - panel_height

    # Semi-transparent black panel.
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, top),
        (width, height),
        (0, 0, 0),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0,
        frame,
    )

    # Title.
    cv2.putText(
        frame,
        "Scene:",
        (
            15,
            top + 30,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    lines = wrap_text(
        description,
        72,
    )

    lines = lines[:5]

    y = top + 62

    for line in lines:
        cv2.putText(
            frame,
            line,
            (
                15,
                y,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        y += 25


# ============================================================
# DRAW HEADER
# ============================================================

def draw_header(frame):
    height, width = frame.shape[:2]

    cv2.rectangle(
        frame,
        (0, 0),
        (width, 62),
        (20, 20, 20),
        -1,
    )

    cv2.putText(
        frame,
        "THIRDEYE - COMBINED SCENE",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.88,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ============================================================
# DRAW STATUS
# ============================================================

def draw_status(
    frame,
    object_count,
    fps,
    busy,
    yolo_time=0.0,
    vlm_time=0.0,
):
    height = frame.shape[0]

    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (15, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (160, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    status = (
        "VLM: ANALYZING..."
        if busy
        else "VLM: READY"
    )

    cv2.putText(
        frame,
        status,
        (270, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Compact performance information for development/debugging.
    perf_text = f"YOLO {yolo_time:.2f}s | VLM {vlm_time:.2f}s"
    cv2.putText(
        frame,
        perf_text,
        (470, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    global latest_frame
    global latest_objects
    global latest_relationships
    global stop_vlm_thread
    global latest_yolo_time
    global average_yolo_time
    global yolo_measurements

    print("\nOpening camera...")

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    # Fallback if DirectShow does not open the camera.
    if not cap.isOpened():
        print("DirectShow camera open failed. Trying default backend...")
        cap.release()

        cap = cv2.VideoCapture(
            CAMERA_INDEX,
        )

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    # Camera resolution.
    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH,
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT,
    )

    # Reduce camera buffering where supported.
    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1,
    )

    # Start VLM background worker.
    worker = threading.Thread(
        target=vlm_worker,
        daemon=True,
    )

    worker.start()

    print("\nThirdEye Combined Scene started.")
    print("Press Q to quit.")
    print(
        f"VLM analysis interval: "
        f"{VLM_INTERVAL:.1f} seconds"
    )
    print(
        f"VLM image size: "
        f"{VLM_IMAGE_WIDTH}x{VLM_IMAGE_HEIGHT}"
    )
    print(
        "Fast mode: YOLO scene description is displayed immediately "
        "while VLM runs in the background."
    )
    print("Performance logging: YOLO timing every 10 measurements; "
          "VLM timing after every completed analysis.")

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

            # ====================================================
            # FPS
            # ====================================================

            current_time = time.time()
            elapsed = current_time - previous_time
            previous_time = current_time

            if elapsed > 0:
                current_fps = 1.0 / elapsed

                if fps == 0:
                    fps = current_fps
                else:
                    fps = (
                        0.90 * fps
                        + 0.10 * current_fps
                    )

            # ====================================================
            # YOLO
            # ====================================================

            if (
                frame_counter % YOLO_EVERY_N_FRAMES == 0
            ):
                # Measure YOLO inference separately from relationship calculation.
                yolo_start = time.perf_counter()
                cached_objects = detect_objects(frame)
                yolo_elapsed = time.perf_counter() - yolo_start

                cached_relationships = (
                    calculate_relationships(
                        cached_objects
                    )
                )

                with vlm_lock:
                    latest_yolo_time = yolo_elapsed
                    yolo_measurements += 1
                    if yolo_measurements == 1:
                        average_yolo_time = yolo_elapsed
                    else:
                        average_yolo_time = (
                            0.90 * average_yolo_time
                            + 0.10 * yolo_elapsed
                        )

                if yolo_measurements == 1 or yolo_measurements % 10 == 0:
                    print(
                        f"[PERFORMANCE] YOLO inference time: "
                        f"{yolo_elapsed:.3f} seconds | "
                        f"average: {average_yolo_time:.3f} seconds | "
                        f"objects: {len(cached_objects)}"
                    )

            objects = cached_objects
            relationships = cached_relationships

            # ====================================================
            # SEND LATEST DATA TO VLM THREAD
            # ====================================================

            with vlm_lock:
                latest_frame = frame.copy()

                latest_objects = [
                    obj.copy()
                    for obj in objects
                ]

                latest_relationships = [
                    relation.copy()
                    for relation in relationships
                ]

                current_description = vlm_description
                current_vlm_busy = vlm_busy
                current_vlm_has_result = vlm_has_result
                current_yolo_time = latest_yolo_time
                current_vlm_time = latest_vlm_time

            # ====================================================
            # FAST DISPLAY DESCRIPTION
            # ====================================================
            # YOLO + geometry is available immediately and is used
            # while SmolVLM is still analyzing the frame. This prevents
            # the UI from waiting several seconds for VLM output.
            instant_description = build_yolo_scene_summary(
                objects,
                relationships,
                frame.shape,
            )

            if current_vlm_busy or not current_vlm_has_result:
                display_description = instant_description
            else:
                display_description = current_description

            # ====================================================
            # DRAW
            # ====================================================

            draw_objects(
                frame,
                objects,
            )

            draw_relationships(
                frame,
                objects,
                relationships,
            )

            draw_header(frame)

            draw_scene_panel(
                frame,
                display_description,
            )

            draw_status(
                frame,
                len(objects),
                fps,
                current_vlm_busy,
                current_yolo_time,
                current_vlm_time,
            )

            # ====================================================
            # DISPLAY
            # ====================================================

            cv2.imshow(
                WINDOW_NAME,
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

    except KeyboardInterrupt:
        print("\nStopping ThirdEye...")

    except Exception as error:
        print("\nMAIN LOOP ERROR:")
        print(
            type(error).__name__,
            ":",
            error,
        )

    finally:
        stop_vlm_thread = True

        # Give the worker a short chance to notice the stop flag.
        time.sleep(0.1)

        cap.release()

        cv2.destroyAllWindows()

        print("\n" + "=" * 70)
        print("THIRDEYE PERFORMANCE SUMMARY")
        print("-" * 70)
        print(f"YOLO measurements : {yolo_measurements}")
        print(f"YOLO average time : {average_yolo_time:.3f} seconds")
        print(f"VLM measurements  : {vlm_measurements}")
        print(f"VLM average time  : {average_vlm_time:.3f} seconds")
        print("Note: YOLO and VLM run asynchronously, so their times should not be added as the actual end-to-end latency.")
        print("=" * 70)

        print("\nThirdEye Combined Scene stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
