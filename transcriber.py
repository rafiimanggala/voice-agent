import numpy as np

_MODEL_CACHE: dict[str, bool] = {}


def _model_id(name: str) -> str:
    sizes = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "base": "mlx-community/whisper-base-mlx-q4",
        "small": "mlx-community/whisper-small-mlx",
    }
    return sizes.get(name, sizes["tiny"])


class Transcriber:
    def __init__(self, model: str = "tiny", language: str = "en"):
        self.model_name = model
        self.language = language
        self._model_id = _model_id(model)
        self._warm_up()

    def _warm_up(self) -> None:
        if self._model_id in _MODEL_CACHE:
            return
        import mlx_whisper  # noqa: F401
        silence = np.zeros(16000, dtype=np.float32)
        self._run_transcription(silence)
        _MODEL_CACHE[self._model_id] = True

    def transcribe(self, audio: np.ndarray) -> str:
        result = self._run_transcription(audio)
        text = result.get("text", "").strip()
        return text

    def _run_transcription(self, audio: np.ndarray) -> dict:
        import mlx_whisper
        kwargs: dict = {"path_or_hf_repo": self._model_id}
        if self.language != "auto":
            kwargs["language"] = self.language
        return mlx_whisper.transcribe(audio, **kwargs)
