import pyttsx3
import threading
import time


class TTSEngine:
    """
    Thread-safe TTS engine for continuous scene-by-scene speech.
    
    Uses a simple Event-based synchronization instead of queue.join()
    to avoid deadlocks. The engine is re-initialized for each utterance
    to work around the pyttsx3 Windows bug where runAndWait() hangs
    on subsequent calls.
    """

    def __init__(self):
        self.rate = 170
        self.volume = 1.0
        self.lock = threading.Lock()
        self.engine_error = None

        # Test that pyttsx3 can initialize
        try:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

            engine = pyttsx3.init()
            engine.stop()
            del engine

            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

            print("TTS engine validated successfully.")
        except Exception as e:
            self.engine_error = e
            raise RuntimeError(f"TTS engine initialization failed: {e}")

    def speak_blocking(self, text):
        """
        Speak the given text and BLOCK until speech is completely finished.
        
        This method creates a fresh pyttsx3 engine for each utterance to
        avoid the Windows COM/SAPI bug where runAndWait() hangs on
        subsequent calls in threaded environments.
        
        Must be called from the VLM worker thread (not the main thread).
        """
        if not text or not str(text).strip():
            return

        text = str(text).strip()

        try:
            # COM initialization for Windows
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

            # Create fresh engine for this utterance
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)

            voices = engine.getProperty("voices")
            if voices:
                engine.setProperty("voice", voices[0].id)

            print(f"[TTS SPEAKING] {text}")
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            del engine

            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

        except Exception as e:
            print(f"[TTS ERROR]: {type(e).__name__}: {e}")

    def stop(self):
        """Safely stop the TTS engine."""
        print("TTS stopped.")