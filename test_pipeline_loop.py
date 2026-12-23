import time
import threading
import queue
import pythoncom
import pyttsx3

# Test TTS Engine
class TTSEngine:
    def __init__(self):
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._tts_worker, daemon=True)
        self.worker.start()

    def _tts_worker(self):
        pythoncom.CoInitialize()
        engine = pyttsx3.init()
        engine.setProperty("rate", 170)
        while True:
            text = self.queue.get()
            if text is None:
                self.queue.task_done()
                break
            print(f"[TTS WORKER SPEAKING] {text}")
            engine.say(text)
            engine.runAndWait()
            self.queue.task_done()
        pythoncom.CoUninitialize()

    def speak(self, text):
        self.queue.put(text)

# Test VLM Worker loop simulation
tts = TTSEngine()

def simulated_vlm_worker():
    scene_id = 0
    for i in range(5):
        scene_id += 1
        print(f"\n--- FROZEN SCENE #{scene_id} ---")
        print("Simulating VLM Analysis...")
        time.sleep(0.5) # Simulated 0.5s VLM
        
        description = f"Scene number {scene_id} contains a person standing near the center."
        print(f"Generated Description: {description}")
        
        print(f"[TTS] Speaking Scene #{scene_id}...")
        tts.speak(description)
        tts.queue.join()
        print(f"[TTS] Scene #{scene_id} audio complete.")
        
        print("[BREAK] Pausing 1.0s before next scene...")
        time.sleep(1.0)
        print(f"Scene #{scene_id} cycle complete.")

print("Starting pipeline loop test...")
simulated_vlm_worker()
print("Pipeline loop test finished successfully!")
