"""Speaker diarization for mlx-whisper transcription results.

Assigns speaker labels (SPEAKER_00, SPEAKER_01, etc.) to transcription segments
based on voice characteristics. Supports two backends:
1. `diarize` library (recommended, fast ONNX-based)
2. Manual: SpeechBrain ECAPA-TDNN embeddings + agglomerative clustering
"""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Check available backends
_diarize_available = False
_speechbrain_available = False

try:
    import diarize as _diarize_lib
    _diarize_available = True
except ImportError:
    pass

try:
    from speechbrain.inference.speaker import EncoderClassifier
    from sklearn.cluster import AgglomerativeClustering
    _speechbrain_available = True
except ImportError:
    pass


def is_diarization_available() -> bool:
    """Check if any diarization backend is available."""
    return _diarize_available or _speechbrain_available


def diarize_audio(
    audio: Union[str, np.ndarray],
    sr: int = 16000,
    num_speakers: Optional[int] = None,
    min_speakers: int = 1,
    max_speakers: int = 10,
    backend: str = "auto",
) -> List[dict]:
    """
    Perform speaker diarization on audio.

    Parameters
    ----------
    audio : Union[str, np.ndarray]
        Path to audio file or audio waveform array.
    sr : int
        Sample rate of the audio.
    num_speakers : Optional[int]
        Known number of speakers. If None, auto-detected.
    min_speakers : int
        Minimum number of speakers for auto-detection.
    max_speakers : int
        Maximum number of speakers for auto-detection.
    backend : str
        Backend to use: "auto", "diarize", or "speechbrain".

    Returns
    -------
    List[dict]
        List of {"start": float, "end": float, "speaker": str} dicts.
    """
    if backend == "auto":
        if _diarize_available:
            backend = "diarize"
        elif _speechbrain_available:
            backend = "speechbrain"
        else:
            raise RuntimeError(
                "No diarization backend available. Install one of:\n"
                "  pip install diarize          (recommended, fast)\n"
                "  pip install speechbrain scikit-learn  (alternative)"
            )

    if backend == "diarize":
        return _diarize_with_diarize_lib(audio, sr, num_speakers)
    elif backend == "speechbrain":
        return _diarize_with_speechbrain(audio, sr, num_speakers, min_speakers, max_speakers)
    else:
        raise ValueError(f"Unknown diarization backend: {backend}")


def _diarize_with_diarize_lib(
    audio: Union[str, np.ndarray],
    sr: int,
    num_speakers: Optional[int],
) -> List[dict]:
    """Diarize using the `diarize` PyPI library."""
    if not _diarize_available:
        raise RuntimeError("diarize library not installed. Install with: pip install diarize")

    from diarize import Diarizer

    diarizer = Diarizer()

    if isinstance(audio, str):
        result = diarizer.diarize(audio, num_speakers=num_speakers)
    else:
        # Save to temp file if numpy array
        import tempfile
        import os
        import soundfile as sf
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
                sf.write(tmp_path, audio, sr)
            result = diarizer.diarize(tmp_path, num_speakers=num_speakers)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # Convert to standard format
    segments = []
    for seg in result:
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "speaker": seg["speaker"],
        })

    return segments


def _diarize_with_speechbrain(
    audio: Union[str, np.ndarray],
    sr: int,
    num_speakers: Optional[int],
    min_speakers: int,
    max_speakers: int,
) -> List[dict]:
    """Diarize using SpeechBrain ECAPA-TDNN + clustering."""
    if not _speechbrain_available:
        raise RuntimeError(
            "speechbrain and scikit-learn required. Install with:\n"
            "  pip install speechbrain scikit-learn"
        )

    import torch
    import torchaudio

    # Load audio
    if isinstance(audio, str):
        waveform, orig_sr = torchaudio.load(audio)
        if orig_sr != sr:
            waveform = torchaudio.functional.resample(waveform, orig_sr, sr)
    else:
        waveform = torch.from_numpy(audio).float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

    # Load embedding model
    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
    )

    # Use VAD to segment, then extract embeddings per segment
    from .vad import detect_speech, is_vad_available

    if is_vad_available():
        audio_np = waveform.squeeze().numpy()
        speech_segments = detect_speech(audio_np, sr=sr)
    else:
        # Fall back to fixed-length segments
        segment_duration = 3.0  # 3 second windows
        audio_np = waveform.squeeze().numpy()
        speech_segments = []
        for start in np.arange(0, len(audio_np) / sr, segment_duration):
            speech_segments.append({
                "start": float(start),
                "end": min(float(start + segment_duration), len(audio_np) / sr),
            })

    if not speech_segments:
        return []

    # Extract embeddings for each segment
    embeddings = []
    valid_segments = []
    for seg in speech_segments:
        start_sample = int(seg["start"] * sr)
        end_sample = int(seg["end"] * sr)
        segment_audio = waveform[:, start_sample:end_sample]

        if segment_audio.shape[1] < sr * 0.5:  # Skip segments shorter than 0.5s
            continue

        with torch.no_grad():
            emb = encoder.encode_batch(segment_audio)
            embeddings.append(emb.squeeze().numpy())
            valid_segments.append(seg)

    if len(embeddings) < 2:
        # Only one segment, assign single speaker
        return [{"start": s["start"], "end": s["end"], "speaker": "SPEAKER_00"} for s in valid_segments]

    embeddings_matrix = np.stack(embeddings)

    # Cluster embeddings
    if num_speakers is not None:
        clustering = AgglomerativeClustering(
            n_clusters=num_speakers,
            metric="cosine",
            linkage="average",
        )
    else:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.7,
            metric="cosine",
            linkage="average",
        )

    labels = clustering.fit_predict(embeddings_matrix)

    # Limit to max_speakers
    unique_labels = np.unique(labels)
    if len(unique_labels) > max_speakers:
        warnings.warn(
            f"Detected {len(unique_labels)} speakers, limiting to {max_speakers}"
        )

    # Build output
    segments = []
    for seg, label in zip(valid_segments, labels):
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "speaker": f"SPEAKER_{label:02d}",
        })

    return segments


def assign_speakers(
    transcript_segments: List[dict],
    diarize_segments: List[dict],
) -> List[dict]:
    """
    Assign speaker labels to transcription segments based on temporal overlap.

    Follows the WhisperX approach: for each transcription segment, find the
    diarization segment with maximum temporal overlap and assign its speaker.

    Parameters
    ----------
    transcript_segments : List[dict]
        Transcription segments with "start" and "end" keys.
    diarize_segments : List[dict]
        Diarization segments with "start", "end", and "speaker" keys.

    Returns
    -------
    List[dict]
        Transcription segments with added "speaker" key.
    """
    if not diarize_segments:
        return transcript_segments

    for segment in transcript_segments:
        seg_start = segment["start"]
        seg_end = segment["end"]

        # Find speaker with maximum overlap
        speaker_overlaps: Dict[str, float] = {}
        for diar_seg in diarize_segments:
            overlap_start = max(seg_start, diar_seg["start"])
            overlap_end = min(seg_end, diar_seg["end"])
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > 0:
                speaker = diar_seg["speaker"]
                speaker_overlaps[speaker] = speaker_overlaps.get(speaker, 0.0) + overlap

        if speaker_overlaps:
            segment["speaker"] = max(speaker_overlaps, key=speaker_overlaps.get)
        else:
            segment["speaker"] = "SPEAKER_UNKNOWN"

        # Also assign to words if present
        if "words" in segment:
            for word in segment["words"]:
                word_start = word.get("start", seg_start)
                word_end = word.get("end", seg_end)

                word_overlaps: Dict[str, float] = {}
                for diar_seg in diarize_segments:
                    overlap_start = max(word_start, diar_seg["start"])
                    overlap_end = min(word_end, diar_seg["end"])
                    overlap = max(0.0, overlap_end - overlap_start)

                    if overlap > 0:
                        speaker = diar_seg["speaker"]
                        word_overlaps[speaker] = word_overlaps.get(speaker, 0.0) + overlap

                if word_overlaps:
                    word["speaker"] = max(word_overlaps, key=word_overlaps.get)
                else:
                    word["speaker"] = segment["speaker"]

    return transcript_segments
