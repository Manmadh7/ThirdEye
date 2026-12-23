import time
import torch
import cv2
import numpy as np
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"

print("Loading model and processor...")
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = Idefics3ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
)
model.eval()

# Dummy image (BGR 640x480)
dummy_np = np.zeros((480, 640, 3), dtype=np.uint8)
rgb = cv2.cvtColor(dummy_np, cv2.COLOR_BGR2RGB)
pil_img = Image.fromarray(rgb)

prompt = "Describe the scene briefly for a visually impaired user. Person detected on the left."

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}
        ]
    }
]

# Set image processor options FIRST
processor.image_processor.do_image_splitting = False

formatted = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs_opt = processor(text=formatted, images=[pil_img], return_tensors="pt")

print("Optimized input_ids shape (do_image_splitting=False):", inputs_opt["input_ids"].shape)

# Warmup
with torch.inference_mode():
    _ = model.generate(**inputs_opt, max_new_tokens=5, do_sample=False)

# Test timed run
t0 = time.perf_counter()
with torch.inference_mode():
    out = model.generate(**inputs_opt, max_new_tokens=25, do_sample=False)
t1 = time.perf_counter()

print(f"Optimized generate time: {t1 - t0:.3f}s")
decoded = processor.decode(out[0][inputs_opt['input_ids'].shape[1]:], skip_special_tokens=True)
print("Decoded output:", decoded)
