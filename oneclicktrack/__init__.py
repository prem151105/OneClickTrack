"""OneClickTrack: click any object in a video and track it with a frozen self-supervised ViT."""
from .config import TrackerConfig
from .tracker import StepResult, Track, Tracker

__version__ = "1.0.0"
__all__ = ["Tracker", "TrackerConfig", "Track", "StepResult", "__version__"]
