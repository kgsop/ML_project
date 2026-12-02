from __future__ import annotations

from queue import Queue
import threading


class SpeechEngine:
    """Queue-backed offline speech that never blocks the webcam loop."""

    def __init__(self) -> None:
        try:
            import pyttsx3
        except ImportError:
            self._pyttsx3 = None
        else:
            self._pyttsx3 = pyttsx3

        self._requests: Queue[str | None] = Queue()
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._speaking: str | None = None
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="isl-speech-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def available(self) -> bool:
        return self._pyttsx3 is not None

    def speak(self, text: str) -> bool:
        text = text.strip()
        if not text or not self.available:
            return False

        with self._lock:
            if text in self._pending or text == self._speaking:
                return False
            self._pending.add(text)
            self._requests.put(text)
        return True

    def close(self) -> None:
        self._requests.put(None)

    def _worker_loop(self) -> None:
        while True:
            text = self._requests.get()
            if text is None:
                self._requests.task_done()
                return

            with self._lock:
                self._pending.discard(text)
                self._speaking = text

            try:
                engine = self._pyttsx3.init()
                try:
                    engine.say(text)
                    engine.runAndWait()
                finally:
                    engine.stop()
            except Exception as error:
                print(f"Speech error: {error}")
            finally:
                with self._lock:
                    self._speaking = None
                self._requests.task_done()
