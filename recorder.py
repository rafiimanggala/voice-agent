import numpy as np
import sounddevice as sd
import time


def is_silent(audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
    rms = np.sqrt(np.mean(audio_chunk.astype(np.float64) ** 2))
    return bool(rms < threshold)


class Recorder:
    def __init__(self, sample_rate: int = 16000,
                 silence_threshold: float = 0.01,
                 silence_duration: float = 1.5):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.silence_duration = silence_duration
        self.is_recording = False
        self._frames: list[np.ndarray] = []

    def record_until_silence(self) -> np.ndarray:
        self.is_recording = True
        self._frames = []
        silence_start = None
        chunk_size = int(self.sample_rate * 0.1)  # 100ms chunks

        with sd.InputStream(samplerate=self.sample_rate, channels=1,
                            dtype="float32", blocksize=chunk_size) as stream:
            while self.is_recording:
                audio_chunk, _ = stream.read(chunk_size)
                audio_chunk = audio_chunk.flatten()
                self._frames.append(audio_chunk)

                if is_silent(audio_chunk, self.silence_threshold):
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start >= self.silence_duration:
                        break
                else:
                    silence_start = None

                # Safety: max 30 seconds
                total_samples = sum(len(f) for f in self._frames)
                if total_samples >= self.sample_rate * 30:
                    break

        self.is_recording = False
        if not self._frames:
            return np.array([], dtype=np.float32)
        return np.concatenate(self._frames)

    def stop(self) -> None:
        self.is_recording = False
