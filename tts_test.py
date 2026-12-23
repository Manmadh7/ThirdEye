from tts_engine import TTSEngine
import time

tts = TTSEngine()

tts.speak(
    "There is a bottle on your left and a person ahead."
)

time.sleep(5)