"""Voice Activity Detection using Silero VAD for silence skipping."""

import os
import urllib.request
from typing import List, Optional, Tuple

import numpy as np

# Optional dependency
_onnxruntime_available = False
try:
    import onnxruntime
    _onnxruntime_available = True
except ImportError:
    pass


SILERO_VAD_URL = "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"
SILERO_CACHE_DIR = os.path.expanduser("~/.cache/silero-vad")
SILERO_MODEL_PATH = os.path.join(SILERO_CACHE_DIR, "silero_vad.onnx")


def is_vad_available() -> bool:
    """Check if VAD dependencies are available."""
    return _onnxruntime_available


def _download_silero_model() -> str:
    """Download Silero VAD ONNX model if not cached."""
    if os.path.exists(SILERO_MODEL_PATH):
        return SILERO_MODEL_PATH

    os.makedirs(SILERO_CACHE_DIR, exist_ok=True)
    print(f"Downloading Silero VAD model to {SILERO_MODEL_PATH}...")
    tmp_path = SILERO_MODEL_PATH + ".tmp"
    try:
        urllib.request.urlretrieve(SILERO_VAD_URL, tmp_path)
        os.rename(tmp_path, SILERO_MODEL_PATH)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return SILERO_MODEL_PATH


class SileroVAD:
    """Silero VAD wrapper using ONNX Runtime."""

    def __init__(self):
        if not _onnxruntime_available:
            raise RuntimeError(
                "onnxruntime is required for VAD. Install with: pip install onnxruntime"
            )
        model_path = _download_silero_model()
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            model_path, sess_options=opts
        )
        self._reset_state()

    def _reset_state(self):
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)

    def __call__(self, audio_chunk: np.ndarray) -> float:
        """Run VAD on a single audio chunk. Returns speech probability [0, 1]."""
        if audio_chunk.ndim == 1:
            audio_chunk = audio_chunk[np.newaxis, :]

        ort_inputs = {
            "input": audio_chunk.astype(np.float32),
            "h": self._h,
            "c": self._c,
            "sr": self._sr,
        }
        out, self._h, self._c = self.session.run(None, ort_inputs)
        return float(out.squeeze())


def detect_speech(
    audio: np.ndarray,
    sr: int = 16000,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 500,
    window_size_ms: int = 30,
) -> List[dict]:
    """
    Detect speech regions in audio using Silero VAD.

    Parameters
    ----------
    audio : np.ndarray
        Audio waveform at the given sample rate.
    sr : int
        Sample rate (must be 16000 for Silero VAD).
    threshold : float
        Speech probability threshold (0.0 to 1.0).
    min_speech_duration_ms : int
        Minimum speech segment duration in milliseconds.
    min_silence_duration_ms : int
        Minimum silence duration to split segments.
    window_size_ms : int
        VAD window size in milliseconds (30 or 60 for Silero).

    Returns
    -------
    List[dict]
        List of {"start": float, "end": float} dicts with times in seconds.
    """
    if not _onnxruntime_available:
        raise RuntimeError(
            "onnxruntime is required for VAD. Install with: pip install onnxruntime"
        )

    vad = SileroVAD()
    window_size = int(sr * window_size_ms / 1000)
    min_speech_samples = int(sr * min_speech_duration_ms / 1000)
    min_silence_samples = int(sr * min_silence_duration_ms / 1000)

    # Run VAD on windows
    speech_probs = []
    for i in range(0, len(audio), window_size):
        chunk = audio[i : i + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)))
        prob = vad(chunk)
        speech_probs.append(prob)

    # Find speech regions
    is_speech = [p >= threshold for p in speech_probs]

    segments = []
    current_start = None
    silence_count = 0

    for i, speech in enumerate(is_speech):
        if speech:
            if current_start is None:
                current_start = i * window_size
            silence_count = 0
        else:
            if current_start is not None:
                silence_count += window_size
                if silence_count >= min_silence_samples:
                    # End of speech segment
                    end = (i * window_size) - silence_count + window_size
                    duration = end - current_start
                    if duration >= min_speech_samples:
                        segments.append({
                            "start": current_start / sr,
                            "end": end / sr,
                        })
                    current_start = None
                    silence_count = 0

    # Handle last segment
    if current_start is not None:
        end = len(audio)
        duration = end - current_start
        if duration >= min_speech_samples:
            segments.append({
                "start": current_start / sr,
                "end": end / sr,
            })

    return segments


def merge_segments(
    segments: List[dict],
    max_duration: float = 30.0,
    padding: float = 0.2,
) -> List[dict]:
    """
    Merge adjacent speech segments and split long ones.

    Parameters
    ----------
    segments : List[dict]
        Speech segments from detect_speech().
    max_duration : float
        Maximum segment duration in seconds (should match Whisper's 30s window).
    padding : float
        Padding to add before/after each segment in seconds.

    Returns
    -------
    List[dict]
        Merged segments, each <= max_duration seconds.
    """
    if not segments:
        return []

    # Add padding
    padded = []
    for seg in segments:
        padded.append({
            "start": max(0.0, seg["start"] - padding),
            "end": seg["end"] + padding,
        })

    # Merge overlapping/adjacent segments
    merged = [padded[0].copy()]
    for seg in padded[1:]:
        if seg["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
        else:
            merged.append(seg.copy())

    # Split segments longer than max_duration
    final = []
    for seg in merged:
        duration = seg["end"] - seg["start"]
        if duration <= max_duration:
            final.append(seg)
        else:
            # Split at max_duration boundaries
            start = seg["start"]
            while start < seg["end"]:
                end = min(start + max_duration, seg["end"])
                final.append({"start": start, "end": end})
                start = end

    return final
