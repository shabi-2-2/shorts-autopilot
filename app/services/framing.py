"""Clip framing: Gemini-chosen crop strategies and their deterministic geometry.

The planner selects a *framing* for every clip and FFmpeg executes it
deterministically. Everything that decides or executes a framing goes through
this module so the schema, the validation and the pixel maths cannot drift
apart.

Strategies
----------

``fill_crop``
    Fill the whole 9:16 output with the source, cropping whatever does not fit.
    Centred unless a focal point is supplied. This is the safe default.
``fit_pad``
    Keep the *entire* source frame and letterbox/pillarbox the remainder with
    black padding (the same look as the existing ``pad`` render strategy).
``subject_crop``
    Crop around an explicit normalized focal point ``(focal_x, focal_y)``, so a
    subject that is not centered stays in frame.

Coordinates
-----------

Focal coordinates are normalized to the **source frame**: ``(0, 0)`` is the
top-left of the source, ``(1, 1)`` the bottom-right, ``(0.5, 0.5)`` the centre.
They are rejected (never clamped) when they fall outside ``[0, 1]``, so a
malformed model reply can never silently move a crop somewhere unintended. The
resulting *pixel* window is clamped to the source bounds, which is the only way
a valid focal point can still push a window past an edge.

Geometry
--------

``fill_crop``/``subject_crop`` crop in the source's own pixel space first and
then scale the window to the output size, so the crop is applied exactly once
and the window is always inside the source::

    crop=W:H:X:Y,scale=1080:1920

``fit_pad`` fits the source inside the frame and pads the rest::

    scale=W:H,pad=1080:1920:X:Y

Dimensions and offsets are forced to even numbers because the renderer encodes
yuv420p (chroma subsampled by 2). Rounding to whole even pixels can change the
aspect ratio by well under one pixel, which the final scale absorbs.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

STRATEGY_FILL_CROP = "fill_crop"
STRATEGY_FIT_PAD = "fit_pad"
STRATEGY_SUBJECT_CROP = "subject_crop"

#: Every strategy the planner may choose, most conservative first.
FRAMING_STRATEGIES: tuple[str, ...] = (
    STRATEGY_FILL_CROP,
    STRATEGY_FIT_PAD,
    STRATEGY_SUBJECT_CROP,
)

DEFAULT_STRATEGY = STRATEGY_FILL_CROP
DEFAULT_FOCAL = 0.5

#: The project's Shorts output size. Defined here because it is framing input as
#: well as render output, and the renderer's own defaults mirror these values.
DEFAULT_TARGET_WIDTH = 1080
DEFAULT_TARGET_HEIGHT = 1920
DEFAULT_TARGET_SIZE: tuple[int, int] = (DEFAULT_TARGET_WIDTH, DEFAULT_TARGET_HEIGHT)

#: Provenance of a framing, recorded so a guess is never passed off as evidence.
SOURCE_DEFAULT = "default"  # deterministic fallback, no model input
SOURCE_PLAN = "plan"  # chosen by the text-only planning call
SOURCE_VISION = "vision"  # chosen with sampled frames supplied to the model
FRAMING_SOURCES: frozenset[str] = frozenset(
    {SOURCE_DEFAULT, SOURCE_PLAN, SOURCE_VISION}
)

MAX_REASON_CHARS = 300

#: Structured-output schema for a single framing object. Shared by the plan
#: schema (``framing`` per clip) and the bounded vision request.
FRAMING_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "strategy": {
            "type": "string",
            "enum": list(FRAMING_STRATEGIES),
        },
        "focal_x": {"type": "number"},
        "focal_y": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["strategy"],
}


class FramingValidationError(ValueError):
    """A framing specification was malformed or out of range."""


@dataclass(frozen=True)
class ClipFraming:
    """A validated framing decision for one clip.

    Construction validates, so any ``ClipFraming`` instance that exists is
    safe to hand to the renderer. ``source`` records *why* the framing looks the
    way it does (deterministic default, text-only plan, or sampled frames).
    """

    strategy: str = DEFAULT_STRATEGY
    focal_x: float = DEFAULT_FOCAL
    focal_y: float = DEFAULT_FOCAL
    source: str = SOURCE_DEFAULT
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.strategy not in FRAMING_STRATEGIES:
            raise FramingValidationError(
                f"Unknown framing strategy {self.strategy!r}; expected one of "
                f"{list(FRAMING_STRATEGIES)}."
            )
        object.__setattr__(self, "focal_x", _checked_focal(self.focal_x, "focal_x"))
        object.__setattr__(self, "focal_y", _checked_focal(self.focal_y, "focal_y"))
        if self.source not in FRAMING_SOURCES:
            raise FramingValidationError(
                f"Unknown framing source {self.source!r}; expected one of "
                f"{sorted(FRAMING_SOURCES)}."
            )
        reason = self.reason
        if reason is not None:
            if not isinstance(reason, str):
                raise FramingValidationError("framing reason must be a string.")
            reason = reason.strip()[:MAX_REASON_CHARS] or None
            object.__setattr__(self, "reason", reason)

    @property
    def is_subject_crop(self) -> bool:
        return self.strategy == STRATEGY_SUBJECT_CROP

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "focal_x": round(self.focal_x, 4),
            "focal_y": round(self.focal_y, 4),
            "source": self.source,
            "reason": self.reason,
        }


def default_framing(*, source: str = SOURCE_DEFAULT) -> ClipFraming:
    """The deterministic fallback: fill the 9:16 frame, centered."""
    return ClipFraming(
        strategy=DEFAULT_STRATEGY,
        focal_x=DEFAULT_FOCAL,
        focal_y=DEFAULT_FOCAL,
        source=source,
    )


def parse_framing(raw: Any, *, source: str = SOURCE_PLAN) -> ClipFraming | None:
    """Validate one framing object from a model reply.

    Returns ``None`` when the field is absent (backwards compatible with plans
    that predate framing). Raises :class:`FramingValidationError` for anything
    malformed or out of range, so invalid crop values are rejected rather than
    guessed at.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise FramingValidationError("framing must be a JSON object.")

    strategy = raw.get("strategy")
    if not isinstance(strategy, str) or not strategy.strip():
        raise FramingValidationError("framing.strategy is required.")
    strategy = strategy.strip()
    if strategy not in FRAMING_STRATEGIES:
        raise FramingValidationError(
            f"Unknown framing strategy {strategy!r}; expected one of "
            f"{list(FRAMING_STRATEGIES)}."
        )

    focal_x = raw.get("focal_x")
    focal_y = raw.get("focal_y")
    if (focal_x is None) != (focal_y is None):
        raise FramingValidationError(
            "framing focal_x and focal_y must be provided together."
        )
    if strategy == STRATEGY_SUBJECT_CROP and focal_x is None:
        raise FramingValidationError(
            "subject_crop requires focal_x and focal_y (normalized 0..1 "
            "coordinates of the subject in the source frame)."
        )

    reason = raw.get("reason")
    if reason is not None and not isinstance(reason, str):
        reason = None

    return ClipFraming(
        strategy=strategy,
        focal_x=DEFAULT_FOCAL if focal_x is None else focal_x,
        focal_y=DEFAULT_FOCAL if focal_y is None else focal_y,
        source=source,
        reason=reason,
    )


def parse_framing_response(raw_text: str, *, source: str = SOURCE_VISION) -> ClipFraming:
    """Parse a framing object out of a raw model response.

    Tolerates a surrounding markdown fence, mirroring the edit planner's
    tolerance, so a wrapper cannot turn a good decision into a failed job.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise FramingValidationError("The model returned an empty framing reply.")
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise FramingValidationError(
                "The model framing reply was not valid JSON."
            ) from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            raise FramingValidationError(
                "The model framing reply was not valid JSON."
            ) from None
    if isinstance(data, Mapping) and "framing" in data and "strategy" not in data:
        # The vision reply may wrap the object; accept both shapes.
        data = data["framing"]
    framing = parse_framing(data, source=source)
    if framing is None:
        raise FramingValidationError("The model framing reply contained no framing.")
    return framing


@dataclass(frozen=True)
class CropGeometry:
    """The exact pixel maths behind one framing decision.

    ``crop_*`` describe the source-space crop window (``fill_crop`` and
    ``subject_crop``); ``scaled_*``/``pad_*`` describe the fitted content and its
    padding offsets (``fit_pad``). Every value is an even integer so the
    yuv420p encode stays chroma aligned.
    """

    strategy: str
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    crop_width: int | None = None
    crop_height: int | None = None
    crop_x: int | None = None
    crop_y: int | None = None
    scaled_width: int | None = None
    scaled_height: int | None = None
    pad_x: int | None = None
    pad_y: int | None = None

    def filter_chain(self, *, fps: int | None = None) -> str:
        """The scale/crop/pad fragment for ``-vf`` (no subtitles, no fps)."""
        if self.strategy == STRATEGY_FIT_PAD:
            chain = (
                f"scale={self.scaled_width}:{self.scaled_height},"
                f"pad={self.target_width}:{self.target_height}:"
                f"{self.pad_x}:{self.pad_y}"
            )
        else:
            chain = (
                f"crop={self.crop_width}:{self.crop_height}:"
                f"{self.crop_x}:{self.crop_y},"
                f"scale={self.target_width}:{self.target_height}"
            )
        if fps and fps > 0:
            chain += f",fps={fps}"
        return chain

    def describe(self) -> str:
        """Compact, log-safe summary (numbers only, no user content)."""
        head = (
            f"{self.strategy} source={self.source_width}x{self.source_height} "
            f"frame={self.target_width}x{self.target_height}"
        )
        if self.strategy == STRATEGY_FIT_PAD:
            return (
                f"{head} fit={self.scaled_width}x{self.scaled_height} "
                f"pad=({self.pad_x},{self.pad_y})"
            )
        return (
            f"{head} crop={self.crop_width}x{self.crop_height}"
            f"+{self.crop_x}+{self.crop_y}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable form, for logs, artifacts and API metadata."""
        return {
            "strategy": self.strategy,
            "source": [self.source_width, self.source_height],
            "target": [self.target_width, self.target_height],
            "crop": (
                [self.crop_width, self.crop_height, self.crop_x, self.crop_y]
                if self.crop_width is not None
                else None
            ),
            "fit": (
                [self.scaled_width, self.scaled_height, self.pad_x, self.pad_y]
                if self.scaled_width is not None
                else None
            ),
        }


def compute_crop_geometry(
    framing: ClipFraming,
    *,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> CropGeometry:
    """Turn a validated framing into exact pixel dimensions and offsets.

    Pure function: the same inputs always give the same filter chain. The crop
    window is positioned around the focal point and clamped to the source
    bounds, so a near-edge subject still yields a valid window.
    """
    for name, value in (
        ("source_width", source_width),
        ("source_height", source_height),
        ("target_width", target_width),
        ("target_height", target_height),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 2:
            raise FramingValidationError(f"{name} must be an integer >= 2.")
    if target_width % 2 or target_height % 2:
        raise FramingValidationError(
            "target dimensions must be even for yuv420p encoding."
        )

    if framing.strategy == STRATEGY_FIT_PAD:
        return _fit_pad_geometry(
            framing, source_width, source_height, target_width, target_height
        )
    return _crop_geometry(
        framing, source_width, source_height, target_width, target_height
    )


def _crop_geometry(
    framing: ClipFraming,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> CropGeometry:
    # Largest window with the target aspect that fits inside the source. Whichever
    # source dimension is relatively tighter is the binding one.
    if source_width * target_height >= source_height * target_width:
        crop_height = _even_floor(source_height)
        crop_width = _even_round(crop_height * target_width / target_height)
    else:
        crop_width = _even_floor(source_width)
        crop_height = _even_round(crop_width * target_height / target_width)

    crop_width = _clamp_even(crop_width, 2, source_width)
    crop_height = _clamp_even(crop_height, 2, source_height)

    # Center the window on the focal point, then clamp to the source bounds.
    crop_x = _clamp(
        _even_round(framing.focal_x * source_width - crop_width / 2),
        0,
        _even_floor(source_width - crop_width),
    )
    crop_y = _clamp(
        _even_round(framing.focal_y * source_height - crop_height / 2),
        0,
        _even_floor(source_height - crop_height),
    )

    return CropGeometry(
        strategy=framing.strategy,
        source_width=source_width,
        source_height=source_height,
        target_width=target_width,
        target_height=target_height,
        crop_width=crop_width,
        crop_height=crop_height,
        crop_x=crop_x,
        crop_y=crop_y,
    )


def _fit_pad_geometry(
    framing: ClipFraming,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> CropGeometry:
    scale = min(target_width / source_width, target_height / source_height)
    # Never upscale past the frame and never drop below two pixels.
    scaled_width = _clamp_even(_even_round(source_width * scale), 2, target_width)
    scaled_height = _clamp_even(_even_round(source_height * scale), 2, target_height)

    pad_x = _even_floor((target_width - scaled_width) / 2)
    pad_y = _even_floor((target_height - scaled_height) / 2)

    return CropGeometry(
        strategy=framing.strategy,
        source_width=source_width,
        source_height=source_height,
        target_width=target_width,
        target_height=target_height,
        scaled_width=scaled_width,
        scaled_height=scaled_height,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def _checked_focal(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FramingValidationError(f"{name} must be a number between 0 and 1.")
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise FramingValidationError(f"{name} must be finite.")
    if not 0.0 <= number <= 1.0:
        raise FramingValidationError(
            f"{name} must be between 0 and 1 (normalized to the source frame), "
            f"got {number}."
        )
    return number


def _even_round(value: float) -> int:
    """Round half up, then down to the nearest even integer."""
    return _to_even(int(math.floor(value + 0.5)))


def _even_floor(value: float) -> int:
    """Floor, then down to the nearest even integer."""
    return _to_even(int(math.floor(value)))


def _to_even(number: int) -> int:
    return number if number % 2 == 0 else number - 1


def _clamp(value: int, low: int, high: int) -> int:
    if high < low:
        return low
    return max(low, min(value, high))


def _clamp_even(value: int, low: int, high: int) -> int:
    return _to_even(_clamp(_to_even(value), _to_even(low), _to_even(high)))


__all__ = [
    "STRATEGY_FILL_CROP",
    "STRATEGY_FIT_PAD",
    "STRATEGY_SUBJECT_CROP",
    "FRAMING_STRATEGIES",
    "FRAMING_RESPONSE_SCHEMA",
    "FRAMING_SOURCES",
    "SOURCE_DEFAULT",
    "SOURCE_PLAN",
    "SOURCE_VISION",
    "DEFAULT_FOCAL",
    "DEFAULT_STRATEGY",
    "DEFAULT_TARGET_SIZE",
    "DEFAULT_TARGET_WIDTH",
    "DEFAULT_TARGET_HEIGHT",
    "MAX_REASON_CHARS",
    "ClipFraming",
    "CropGeometry",
    "FramingValidationError",
    "compute_crop_geometry",
    "default_framing",
    "parse_framing",
    "parse_framing_response",
]
