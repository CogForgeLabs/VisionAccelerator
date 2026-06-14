"""IO helpers: streaming video reader and optional result sinks."""
from .reader import VideoInfo, VideoReader, probe
from .writer import AnnotatedVideoWriter, JsonlWriter, color_for

__all__ = [
    "VideoReader",
    "VideoInfo",
    "probe",
    "AnnotatedVideoWriter",
    "JsonlWriter",
    "color_for",
]
