import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


# ==================================================
# 1. LOAD MODEL
# ==================================================

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"

print("Loading SmolVLM...")

processor = AutoProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    _attn_implementation="eager"
)

model = model.to("cpu")

print("SmolVLM loaded successfully!")


# ==================================================
# 2. OPEN WEBCAM
# ==================================================

print("Opening camera...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access the camera.")
    exit()

print("Camera started successfully!")
print("Press SPACE to analyze the current frame.")
print("Press Q to quit.")


# ==================================================
# 3. CAMERA LOOP
# ==================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # Display camera
    cv2.imshow(
        "ThirdEye - Live VLM",
        frame
    )

    key = cv2.waitKey(1) & 0xFF


    # ==================================================
    # SPACE → ANALYZE IMAGE
    # ==================================================

    if key == ord(" "):

        print()
        print("=" * 60)
        print("Analyzing current camera frame...")
        print("=" * 60)

        # Convert OpenCV BGR → RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert NumPy image → PIL image
        image = Image.fromarray(rgb_frame)


        # ==================================================
        # CREATE PROMPT
        # ==================================================

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {
                        "type": "text",
                        "text": (
                            "Describe the scene for a visually impaired "
                            "person. Mention the important objects and "
                            "their approximate positions such as left, "
                            "center, or right. Keep the description short "
                            "and useful."
                        )
                    }
                ]
            }
        ]


        # ==================================================
        # PREPARE INPUT
        # ==================================================

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )


        # ==================================================
        # MOVE INPUT TO CPU
        # ==================================================

        inputs = {
            key: value.to("cpu")
            if hasattr(value, "to")
            else value
            for key, value in inputs.items()
        }


        # ==================================================
        # RUN VLM
        # ==================================================

        with torch.no_grad():

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False
            )


        # ==================================================
        # REMOVE INPUT TOKENS
        # ==================================================

        input_length = inputs["input_ids"].shape[1]

        generated_ids = generated_ids[:, input_length:]


        # ==================================================
        # CONVERT TO TEXT
        # ==================================================

        description = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]


        # ==================================================
        # DISPLAY DESCRIPTION
        # ==================================================

        print()
        print("THIRDEYE SCENE DESCRIPTION")
        print("-" * 60)
        print(description)
        print("-" * 60)


    # ==================================================
    # Q → QUIT
    # ==================================================

    elif key == ord("q"):

        break


# ==================================================
# 4. RELEASE CAMERA
# ==================================================

cap.release()

cv2.destroyAllWindows()

print("ThirdEye Live VLM stopped.")