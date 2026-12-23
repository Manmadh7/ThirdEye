"""
Test: Verify TTSEngine speaks multiple scenes consecutively without hanging.
This test simulates the vlm_worker pattern: speak_blocking() called in a loop.
"""
import sys
import time

sys.path.insert(0, r"C:\Users\gadem\ThirdEye")

from tts_engine import TTSEngine

print("=" * 60)
print("TEST: Multiple consecutive speak_blocking() calls")
print("=" * 60)

tts = TTSEngine()

scenes = [
    "Scene 1: A person is visible in the center of the frame.",
    "Scene 2: A chair is to the left and a table is to the right.",
    "Scene 3: Two people are standing near a doorway.",
    "Scene 4: A bottle is on the table in front of a laptop.",
    "Scene 5: The hallway is clear with no obstacles ahead.",
]

for i, description in enumerate(scenes, 1):
    print(f"\n--- Speaking Scene #{i} ---")
    start = time.perf_counter()
    tts.speak_blocking(description)
    elapsed = time.perf_counter() - start
    print(f"--- Scene #{i} done in {elapsed:.2f}s ---")
    time.sleep(0.5)  # Brief pause between scenes

tts.stop()
print("\n" + "=" * 60)
print("ALL 5 SCENES SPOKEN SUCCESSFULLY!")
print("=" * 60)
