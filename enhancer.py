"""Audio loading and enhancement shared by the web app and the scripts."""

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
PADDING = 384
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "DTLN_model_finetune2.weights.h5"


class AudioError(ValueError):
    """The audio cannot be processed; the message is safe to show to users."""


def load_model(weights_path=DEFAULT_WEIGHTS):
    """Build the DTLN network and load its weights."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    # TensorFlow is slow to import, so it is only loaded when a model is needed.
    from DTLN_model import DTLN_model

    network = DTLN_model()
    network.build_DTLN_model(norm_stft="_norm_" in weights_path.name)
    network.model.load_weights(str(weights_path))
    return network.model


def load_audio(source):
    """Read a path or file-like object as 16 kHz mono float samples."""
    try:
        samples, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        raise AudioError("The file could not be read as audio.") from error

    if samples.size == 0:
        raise AudioError("The file contains no audio.")
    if not np.isfinite(samples).all():
        raise AudioError("The file contains invalid sample values.")
    return samples


def enhance(model, samples):
    """Return the enhanced signal, with the same length as the input."""
    padded = np.pad(samples, PADDING).astype(np.float32)
    predicted = np.asarray(model.predict_on_batch(padded[np.newaxis, :]))[0]
    return predicted[PADDING:PADDING + len(samples)]


def to_wav_bytes(samples):
    """Encode samples as an in-memory 16-bit WAV file."""
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()
