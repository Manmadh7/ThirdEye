import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


# ==================================================
# 1. MODEL
# ==================================================

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"

print("Loading processor...")

processor = AutoProcessor.from_pretrained(MODEL_NAME)

print("Loading VLM model...")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    _attn_implementation="eager"
)

model = model.to("cpu")

print("Model loaded successfully!")


# ==================================================
# 2. CREATE TEST IMAGE
# ==================================================

print("Creating test image...")

image = Image.new(
    "RGB",
    (640, 480),
    "white"
)


# ==================================================
# 3. CREATE MESSAGE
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
                    "Describe this image in one short sentence. "
                    "Mention the important objects and their positions."
                )
            }
        ]
    }
]


# ==================================================
# 4. PREPARE INPUT
# ==================================================

print("Preparing image and text...")

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
)


# ==================================================
# 5. MOVE INPUT TO CPU
# ==================================================

inputs = {
    key: value.to("cpu") if hasattr(value, "to") else value
    for key, value in inputs.items()
}


# ==================================================
# 6. GENERATE RESPONSE
# ==================================================

print("Running VLM inference...")
print("Please wait...")


with torch.no_grad():

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False
    )


# ==================================================
# 7. REMOVE INPUT TOKENS
# ==================================================

input_length = inputs["input_ids"].shape[1]

generated_ids = generated_ids[:, input_length:]


# ==================================================
# 8. DECODE RESPONSE
# ==================================================

generated_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]


# ==================================================
# 9. DISPLAY RESULT
# ==================================================

print()
print("=" * 60)
print("THIRDEYE VLM RESPONSE")
print("=" * 60)

print(generated_text)

print("=" * 60)
print("VLM TEST COMPLETED")
print("=" * 60)