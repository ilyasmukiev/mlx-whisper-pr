# Copyright © 2023-2024 Apple Inc.

from . import audio, decoding, load_models
from ._version import __version__
from .transcribe import transcribe

# Optional modules (may require additional dependencies)
try:
    from . import vad
except ImportError:
    pass

try:
    from . import speaker_diarize
except ImportError:
    pass
