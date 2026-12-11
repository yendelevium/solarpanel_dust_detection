from dataclasses import dataclass, field
from math import isfinite


DEFAULT_DUST_THRESHOLD = 0.5


@dataclass
class VideoSummary:
    """Accumulate frame-level inference results in constant memory."""

    fps: float
    threshold: float = DEFAULT_DUST_THRESHOLD
    frames: int = field(init=False, default=0)
    clean_frames: int = field(init=False, default=0)
    dusty_frames: int = field(init=False, default=0)
    _min_score: float | None = field(init=False, default=None)
    _max_score: float | None = field(init=False, default=None)
    _score_sum: float = field(init=False, default=0.0)
    _margin_sum: float = field(init=False, default=0.0)
    _previous_label: str | None = field(init=False, default=None)
    _label_changes: int = field(init=False, default=0)
    _dusty_run: int = field(init=False, default=0)
    _longest_dusty_run: int = field(init=False, default=0)
    _first_dusty_frame: int | None = field(init=False, default=None)

    def __post_init__(self):
        if not isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Frame rate must be positive and finite")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Dust threshold must be between 0 and 1")

    def record(self, dust_score: float | None) -> str | None:
        """Record one decoded frame and return its label, if it has a score."""
        if dust_score is not None and not 0.0 <= dust_score <= 1.0:
            raise ValueError(f"Model returned an invalid Dusty score: {dust_score}")

        self.frames += 1
        if dust_score is None:
            self._previous_label = None
            self._dusty_run = 0
            return None

        if self._min_score is None or dust_score < self._min_score:
            self._min_score = dust_score
        if self._max_score is None or dust_score > self._max_score:
            self._max_score = dust_score
        self._score_sum += dust_score
        self._margin_sum += abs(dust_score - self.threshold)

        label = "Dusty" if dust_score > self.threshold else "Clean"
        if label == "Dusty":
            self.dusty_frames += 1
            self._dusty_run += 1
            self._longest_dusty_run = max(self._longest_dusty_run, self._dusty_run)
            if self._first_dusty_frame is None:
                self._first_dusty_frame = self.frames
        else:
            self.clean_frames += 1
            self._dusty_run = 0

        if self._previous_label is not None and self._previous_label != label:
            self._label_changes += 1
        self._previous_label = label
        return label

    def as_dict(self):
        classified = self.clean_frames + self.dusty_frames
        first_dusty = self._first_dusty_frame
        return {
            "fps": self.fps,
            "decoded_duration_seconds": self.frames / self.fps,
            "dust_threshold": self.threshold,
            "frames": {
                "decoded": self.frames,
                "classified": classified,
                "unclassified": self.frames - classified,
                "clean": self.clean_frames,
                "dusty": self.dusty_frames,
            },
            "classified_fraction": classified / self.frames if self.frames else None,
            "dusty_fraction_of_classified_frames": self.dusty_frames / classified if classified else None,
            "dust_score": {
                "min": self._min_score,
                "mean": self._score_sum / classified if classified else None,
                "max": self._max_score,
                "mean_distance_from_threshold": self._margin_sum / classified if classified else None,
            },
            "temporal": {
                "adjacent_label_changes": self._label_changes,
                "first_dusty_frame": first_dusty,
                "first_dusty_seconds": (first_dusty - 1) / self.fps if first_dusty is not None else None,
                "longest_dusty_run_frames": self._longest_dusty_run,
                "longest_dusty_run_seconds": self._longest_dusty_run / self.fps,
            },
        }
