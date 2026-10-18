"""Unit tests for the framing schema, validation and crop geometry.

These tests never touch ffmpeg or the network: they cover the pure maths that
decides *where* a crop/pad lands, which is what makes the rendered pixels
predictable.
"""

from __future__ import annotations

import math

import pytest

from app.services.framing import (
    DEFAULT_FOCAL,
    DEFAULT_TARGET_HEIGHT,
    DEFAULT_TARGET_SIZE,
    DEFAULT_TARGET_WIDTH,
    FRAMING_STRATEGIES,
    FRAMING_SOURCES,
    SOURCE_DEFAULT,
    SOURCE_PLAN,
    SOURCE_VISION,
    STRATEGY_FILL_CROP,
    STRATEGY_FIT_PAD,
    STRATEGY_SUBJECT_CROP,
    ClipFraming,
    FramingValidationError,
    compute_crop_geometry,
    default_framing,
    parse_framing,
    parse_framing_response,
)

TARGET = (DEFAULT_TARGET_WIDTH, DEFAULT_TARGET_HEIGHT)


def _geometry(framing: ClipFraming, source: tuple[int, int]):
    return compute_crop_geometry(
        framing,
        source_width=source[0],
        source_height=source[1],
        target_width=TARGET[0],
        target_height=TARGET[1],
    )


# --- schema and validation -------------------------------------------------


def test_defaults_are_the_safe_fill_crop() -> None:
    framing = default_framing()
    assert framing.strategy == STRATEGY_FILL_CROP
    assert framing.focal_x == DEFAULT_FOCAL
    assert framing.focal_y == DEFAULT_FOCAL
    assert framing.source == SOURCE_DEFAULT
    assert DEFAULT_TARGET_SIZE == (1080, 1920)


def test_all_three_strategies_are_supported() -> None:
    assert set(FRAMING_STRATEGIES) == {
        STRATEGY_FILL_CROP,
        STRATEGY_FIT_PAD,
        STRATEGY_SUBJECT_CROP,
    }


@pytest.mark.parametrize("strategy", sorted(FRAMING_STRATEGIES))
def test_each_strategy_constructs(strategy: str) -> None:
    assert ClipFraming(strategy=strategy).strategy == strategy


def test_unknown_strategy_is_rejected() -> None:
    with pytest.raises(FramingValidationError):
        ClipFraming(strategy="zoom")


def test_unknown_provenance_is_rejected() -> None:
    with pytest.raises(FramingValidationError):
        ClipFraming(source="vibes")


@pytest.mark.parametrize("value", [-0.01, 1.01, 42.0, math.nan, math.inf, -math.inf])
def test_out_of_range_focal_coordinates_are_rejected(value: float) -> None:
    with pytest.raises(FramingValidationError):
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=value)
    with pytest.raises(FramingValidationError):
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_y=value)


@pytest.mark.parametrize("value", ["0.5", None, True, [0.5]])
def test_non_numeric_focal_coordinates_are_rejected(value: object) -> None:
    with pytest.raises(FramingValidationError):
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, 0.1234])
def test_boundary_focal_coordinates_are_accepted(value: float) -> None:
    framing = ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=value, focal_y=value)
    assert 0.0 <= framing.focal_x <= 1.0
    assert isinstance(framing.focal_x, float)


def test_reason_is_optional_and_bounded() -> None:
    assert ClipFraming(reason="  ").reason is None
    long_reason = "x" * 5000
    assert len(ClipFraming(reason=long_reason).reason or "") == 300


def test_to_dict_exposes_strategy_and_focal_point() -> None:
    framing = ClipFraming(
        strategy=STRATEGY_SUBJECT_CROP,
        focal_x=0.25,
        focal_y=0.75,
        source=SOURCE_VISION,
        reason="subject on the left",
    )
    assert framing.to_dict() == {
        "strategy": STRATEGY_SUBJECT_CROP,
        "focal_x": 0.25,
        "focal_y": 0.75,
        "source": SOURCE_VISION,
        "reason": "subject on the left",
    }


# --- parsing (backward compatibility) --------------------------------------


def test_absent_framing_parses_to_none_for_backward_compatibility() -> None:
    assert parse_framing(None) is None


def test_minimal_framing_parses() -> None:
    framing = parse_framing({"strategy": "fit_pad"})
    assert framing is not None
    assert framing.strategy == STRATEGY_FIT_PAD
    assert framing.focal_x == DEFAULT_FOCAL
    assert framing.source == SOURCE_PLAN


def test_focal_point_parses_for_subject_crop() -> None:
    framing = parse_framing(
        {"strategy": "subject_crop", "focal_x": 0.2, "focal_y": 0.9, "reason": "left"}
    )
    assert framing is not None
    assert (framing.focal_x, framing.focal_y) == (0.2, 0.9)
    assert framing.reason == "left"


def test_subject_crop_without_focal_point_is_rejected() -> None:
    with pytest.raises(FramingValidationError):
        parse_framing({"strategy": "subject_crop"})
    with pytest.raises(FramingValidationError):
        parse_framing({"strategy": "subject_crop", "focal_x": 0.4})


def test_half_focal_point_is_rejected() -> None:
    with pytest.raises(FramingValidationError):
        parse_framing({"strategy": "fill_crop", "focal_y": 0.4})


def test_invalid_framing_values_are_rejected_not_clamped() -> None:
    with pytest.raises(FramingValidationError):
        parse_framing({"strategy": "subject_crop", "focal_x": 1.5, "focal_y": 0.5})
    with pytest.raises(FramingValidationError):
        parse_framing({"strategy": "crop_zoom"})
    with pytest.raises(FramingValidationError):
        parse_framing("fill_crop")
    with pytest.raises(FramingValidationError):
        parse_framing({})


def test_framing_sources_are_the_documented_three() -> None:
    assert FRAMING_SOURCES == {SOURCE_DEFAULT, SOURCE_PLAN, SOURCE_VISION}


def test_vision_response_parses_plain_json() -> None:
    framing = parse_framing_response(
        '{"strategy": "subject_crop", "focal_x": 0.1, "focal_y": 0.2}'
    )
    assert framing.strategy == STRATEGY_SUBJECT_CROP
    assert framing.source == SOURCE_VISION


def test_vision_response_tolerates_a_fence() -> None:
    framing = parse_framing_response(
        '```json\n{"strategy": "fit_pad", "reason": "wide shot"}\n```'
    )
    assert framing.strategy == STRATEGY_FIT_PAD


def test_vision_response_accepts_a_wrapper_object() -> None:
    framing = parse_framing_response('{"framing": {"strategy": "fill_crop"}}')
    assert framing.strategy == STRATEGY_FILL_CROP


@pytest.mark.parametrize(
    "payload", ["", "   ", "not json", '{"strategy": "nope"}', '{"nope": 1}']
)
def test_vision_response_rejects_unusable_replies(payload: str) -> None:
    with pytest.raises(FramingValidationError):
        parse_framing_response(payload)


# --- geometry: fill_crop ---------------------------------------------------


def test_fill_crop_on_landscape_crops_the_excess_and_keeps_full_height() -> None:
    geometry = _geometry(default_framing(), (1920, 1080))
    assert (geometry.crop_width, geometry.crop_height) == (608, 1080)
    # 608/1080 is the 9:16 aspect to within a pixel.
    assert abs(geometry.crop_width / geometry.crop_height - 1080 / 1920) < 0.002
    # Centred: (1920 - 608) / 2 = 656.
    assert (geometry.crop_x, geometry.crop_y) == (656, 0)


def test_fill_crop_on_portrait_keeps_the_whole_frame() -> None:
    geometry = _geometry(default_framing(), (1080, 1920))
    assert (geometry.crop_width, geometry.crop_height) == (1080, 1920)
    assert (geometry.crop_x, geometry.crop_y) == (0, 0)


def test_fill_crop_on_square_takes_a_centered_vertical_slice() -> None:
    geometry = _geometry(default_framing(), (1080, 1080))
    assert (geometry.crop_width, geometry.crop_height) == (608, 1080)
    assert (geometry.crop_x, geometry.crop_y) == (236, 0)


def test_fill_crop_upscales_a_small_source_without_cropping_it() -> None:
    geometry = _geometry(default_framing(), (540, 960))
    assert (geometry.crop_width, geometry.crop_height) == (540, 960)
    assert (geometry.crop_x, geometry.crop_y) == (0, 0)


# --- geometry: subject_crop ------------------------------------------------


def test_subject_crop_moves_the_window_towards_the_focal_point() -> None:
    left = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=0.2, focal_y=0.5),
        (1920, 1080),
    )
    right = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=0.8, focal_y=0.5),
        (1920, 1080),
    )
    assert left.crop_x < right.crop_x
    # 0.2 * 1920 - 304 = 80
    assert left.crop_x == 80
    # 0.8 * 1920 - 304 = 1232
    assert right.crop_x == 1232


def test_subject_crop_centres_on_the_focal_point() -> None:
    geometry = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=0.5, focal_y=0.5),
        (1920, 1080),
    )
    focal_px = 0.5 * 1920
    window_centre = geometry.crop_x + geometry.crop_width / 2
    assert abs(focal_px - window_centre) <= 1


@pytest.mark.parametrize("focal", [0.0, 0.01, 0.5, 0.99, 1.0])
@pytest.mark.parametrize("source", [(1920, 1080), (1080, 1920), (1080, 1080), (3840, 2160)])
def test_subject_crop_clamps_to_source_bounds(focal: float, source: tuple[int, int]) -> None:
    geometry = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=focal, focal_y=focal),
        source,
    )
    assert geometry.crop_x >= 0 and geometry.crop_y >= 0
    assert geometry.crop_x + geometry.crop_width <= source[0]
    assert geometry.crop_y + geometry.crop_height <= source[1]
    assert geometry.crop_width % 2 == 0 and geometry.crop_height % 2 == 0
    assert geometry.crop_x % 2 == 0 and geometry.crop_y % 2 == 0


def test_subject_crop_never_exceeds_the_source_for_odd_dimensions() -> None:
    geometry = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=1.0, focal_y=1.0),
        (1921, 1081),
    )
    assert geometry.crop_width <= 1921
    assert geometry.crop_height <= 1081
    assert geometry.crop_x + geometry.crop_width <= 1921
    assert geometry.crop_y + geometry.crop_height <= 1081


# --- geometry: fit_pad -----------------------------------------------------


def test_fit_pad_preserves_the_whole_landscape_frame() -> None:
    geometry = _geometry(ClipFraming(strategy=STRATEGY_FIT_PAD), (1920, 1080))
    assert (geometry.scaled_width, geometry.scaled_height) == (1080, 608)
    assert (geometry.pad_x, geometry.pad_y) == (0, 656)
    assert geometry.scaled_width <= TARGET[0]
    assert geometry.scaled_height <= TARGET[1]


def test_fit_pad_is_a_no_op_for_an_already_vertical_source() -> None:
    geometry = _geometry(ClipFraming(strategy=STRATEGY_FIT_PAD), (1080, 1920))
    assert (geometry.scaled_width, geometry.scaled_height) == (1080, 1920)
    assert (geometry.pad_x, geometry.pad_y) == (0, 0)


def test_fit_pad_letterboxes_a_square_source() -> None:
    geometry = _geometry(ClipFraming(strategy=STRATEGY_FIT_PAD), (1080, 1080))
    assert (geometry.scaled_width, geometry.scaled_height) == (1080, 1080)
    assert (geometry.pad_x, geometry.pad_y) == (0, 420)


@pytest.mark.parametrize(
    "source", [(1920, 1080), (1080, 1920), (1080, 1080), (4000, 100), (100, 4000)]
)
def test_fit_pad_never_crops_and_never_upscales(source: tuple[int, int]) -> None:
    geometry = _geometry(ClipFraming(strategy=STRATEGY_FIT_PAD), source)
    assert geometry.scaled_width <= TARGET[0]
    assert geometry.scaled_height <= TARGET[1]
    assert geometry.pad_x >= 0 and geometry.pad_y >= 0
    assert geometry.pad_x * 2 + geometry.scaled_width <= TARGET[0]
    assert geometry.pad_y * 2 + geometry.scaled_height <= TARGET[1]
    # The fitted size follows from the source aspect: even-pixel rounding may
    # move the derived dimension by at most one pixel, no more.
    source_aspect = source[0] / source[1]
    assert abs(geometry.scaled_width / source_aspect - geometry.scaled_height) <= 1.5
    assert geometry.scaled_width * geometry.scaled_height > 0


# --- geometry: filter chains ----------------------------------------------


def test_fill_crop_filter_chain_applies_the_crop_once() -> None:
    chain = _geometry(default_framing(), (1920, 1080)).filter_chain(fps=30)
    assert chain == "crop=608:1080:656:0,scale=1080:1920,fps=30"
    assert chain.count("crop=") == 1
    assert "force_original_aspect_ratio" not in chain


def test_subject_crop_filter_chain_uses_the_focal_offset() -> None:
    chain = _geometry(
        ClipFraming(strategy=STRATEGY_SUBJECT_CROP, focal_x=0.2, focal_y=0.5),
        (1920, 1080),
    ).filter_chain()
    assert chain == "crop=608:1080:80:0,scale=1080:1920"


def test_fit_pad_filter_chain_pads_around_the_whole_frame() -> None:
    chain = _geometry(ClipFraming(strategy=STRATEGY_FIT_PAD), (1920, 1080)).filter_chain(
        fps=30
    )
    assert chain == "scale=1080:608,pad=1080:1920:0:656,fps=30"


def test_describe_is_log_safe_and_numeric() -> None:
    text = _geometry(default_framing(), (1920, 1080)).describe()
    assert text == "fill_crop source=1920x1080 frame=1080x1920 crop=608x1080+656+0"
    assert "\n" not in text


def test_geometry_dict_is_machine_readable() -> None:
    geometry = _geometry(default_framing(), (1920, 1080))
    assert geometry.to_dict() == {
        "strategy": STRATEGY_FILL_CROP,
        "source": [1920, 1080],
        "target": [1080, 1920],
        "crop": [608, 1080, 656, 0],
        "fit": None,
    }


def test_geometry_rejects_unusable_inputs() -> None:
    with pytest.raises(FramingValidationError):
        compute_crop_geometry(
            default_framing(), source_width=0, source_height=1080,
            target_width=1080, target_height=1920,
        )
    with pytest.raises(FramingValidationError):
        compute_crop_geometry(
            default_framing(), source_width=None, source_height=1080,  # type: ignore[arg-type]
            target_width=1080, target_height=1920,
        )
    with pytest.raises(FramingValidationError):
        # An odd target cannot be encoded as yuv420p.
        compute_crop_geometry(
            default_framing(), source_width=1920, source_height=1080,
            target_width=1081, target_height=1920,
        )
