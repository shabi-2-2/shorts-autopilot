"""Local speech transcription via whisper.cpp.

Design rules enforced here:

* The whisper.cpp CLI is invoked through ``subprocess`` with an argument list
  and ``shell=False``. No user value is ever interpreted by a shell.
* Models are NEVER downloaded and software is NEVER installed from this
  module. If the CLI or the model file is missing, a clear, actionable error
  is raised and the caller stops.
* Only local audio is processed. No audio leaves the machine from here.
* Segment timestamps are always captured; word timestamps are captured when
  the full-JSON output includes them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from app.config import PROJECT_ROOT

ENV_WHISPER_CLI = "WHISPER_CLI_PATH"
ENV_WHISPER_MODEL = "WHISPER_MODEL_PATH"
ENV_WHISPER_TIMEOUT = "WHISPER_TIMEOUT_SECONDS"
ENV_WHISPER_LANGUAGE = "WHISPER_LANGUAGE"
ENV_WHISPER_WORD_TIMESTAMPS = "WHISPER_WORD_TIMESTAMPS"

DEFAULT_CLI_NAME = "whisper-cli"
DEFAULT_TIMEOUT_SECONDS = 900.0
DEFAULT_LANGUAGE = "auto"

# Audio extensions we are willing to hand to whisper.cpp.
ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff", ".caf"}
)


class TranscriptionError(RuntimeError):
    """Base class for transcription problems."""


class WhisperNotInstalledError(TranscriptionError):
    """The whisper.cpp CLI could not be located."""


class WhisperModelMissingError(TranscriptionError):
    """The whisper.cpp model file does not exist."""


class TranscriptionTimeoutError(TranscriptionError):
    """whisper.cpp exceeded the configured timeout."""


class InvalidMediaError(TranscriptionError):
    """The supplied media file is missing or not usable as audio."""


@dataclass(frozen=True)
class TranscriptWord:
    """A single word with start/end times in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptSegment:
    """A transcript segment with start/end times in seconds."""

    start: float
    end: float
    text: str
    words: tuple[TranscriptWord, ...] = ()


@dataclass(frozen=True)
class TranscriptionResult:
    """The full transcription of one audio file."""

    language: str | None
    segments: tuple[TranscriptSegment, ...] = ()
    model: str | None = None

    @property
    def duration(self) -> float:
        """End time of the last segment, or 0.0 when there is no speech."""
        return self.segments[-1].end if self.segments else 0.0

    def as_text(self) -> str:
        """Plain concatenated transcript text."""
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())


@dataclass(frozen=True)
class WhisperConfig:
    """Resolved whisper.cpp configuration."""

    cli_path: str
    model_path: Path
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    language: str = DEFAULT_LANGUAGE
    word_timestamps: bool = False


def resolve_whisper_config(project_root: Path | None = None) -> WhisperConfig:
    """Build a WhisperConfig from the environment.

    Raises:
        WhisperNotInstalledError: CLI not found and no override configured.
        WhisperModelMissingError: model path missing or not a file.
    """
    cli = _resolve_cli(project_root=project_root)
    model = _resolve_model(project_root=project_root)
    timeout = _as_positive_float(
        os.environ.get(ENV_WHISPER_TIMEOUT, ""), DEFAULT_TIMEOUT_SECONDS
    )
    language = os.environ.get(ENV_WHISPER_LANGUAGE, "").strip() or DEFAULT_LANGUAGE
    word_timestamps = _as_bool(os.environ.get(ENV_WHISPER_WORD_TIMESTAMPS, ""))
    return WhisperConfig(
        cli_path=cli,
        model_path=model,
        timeout_seconds=timeout,
        language=language,
        word_timestamps=word_timestamps,
    )


def _resolve_cli(project_root: Path | None = None) -> str:
    configured = os.environ.get(ENV_WHISPER_CLI, "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            root = project_root if project_root is not None else PROJECT_ROOT
            candidate = root / candidate
        if not candidate.exists():
            raise WhisperNotInstalledError(
                f"{ENV_WHISPER_CLI} points to a missing file: {configured}."
            )
        return str(candidate)
    found = shutil.which(DEFAULT_CLI_NAME) or shutil.which("whisper")
    if not found:
        raise WhisperNotInstalledError(
            "whisper.cpp CLI not found. Install it manually (for example: "
            "brew install whisper-cpp) or set WHISPER_CLI_PATH. This tool "
            "never installs software automatically."
        )
    return found


def _resolve_model(project_root: Path | None = None) -> Path:
    configured = os.environ.get(ENV_WHISPER_MODEL, "").strip()
    if not configured:
        raise WhisperModelMissingError(
            "No whisper.cpp model configured. Download a model manually "
            "(for example ggml-base.en.bin from "
            "https://huggingface.co/ggerganov/whisper.cpp) and set "
            "WHISPER_MODEL_PATH to its absolute path. Models are never "
            "downloaded automatically."
        )
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        root = project_root if project_root is not None else PROJECT_ROOT
        candidate = root / candidate

    if not candidate.is_file():
        raise WhisperModelMissingError(
            f"whisper.cpp model not found at {candidate}. Set "
            f"WHISPER_MODEL_PATH to an existing model file."
        )
    return candidate


def transcribe(
    audio_path: Path | str,
    *,
    config: WhisperConfig | None = None,
    work_dir: Path | str | None = None,
) -> TranscriptionResult:
    """Transcribe a local audio file with whisper.cpp.

    Raises:
        InvalidMediaError: file missing, empty, or not an audio extension.
        WhisperNotInstalledError / WhisperModelMissingError: bad local setup.
        TranscriptionTimeoutError: the CLI exceeded its timeout.
        TranscriptionError: any other non-zero exit or unparseable output.
    """
    source = Path(audio_path)
    _validate_audio_input(source)

    cfg = config or resolve_whisper_config()
    cli_path = Path(cfg.cli_path)
    if not cli_path.is_absolute():
        cli_path = PROJECT_ROOT / cli_path
    if not cli_path.exists():
        raise WhisperNotInstalledError(
            f"whisper.cpp CLI not found at {cfg.cli_path!r}."
        )
    model_path = cfg.model_path
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        raise WhisperModelMissingError(
            f"whisper.cpp model not found at {str(model_path)!r}."
        )

    base_tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="whisper-"))
    base_tmp.mkdir(parents=True, exist_ok=True)
    output_prefix = base_tmp / "whisper_out"

    json_flag = "-ojf" if cfg.word_timestamps else "-oj"
    cmd = [
        str(cli_path),
        "-m",
        str(model_path),
        "-f",
        str(source),
        json_flag,
        "-of",
        str(output_prefix),
        "-l",
        cfg.language,
        "-np",
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TranscriptionTimeoutError(
            f"whisper.cpp exceeded the {cfg.timeout_seconds:g}s timeout. "
            f"Shorten the clip or raise WHISPER_TIMEOUT_SECONDS."
        ) from exc
    except FileNotFoundError as exc:  # pragma: no cover - guarded above
        raise WhisperNotInstalledError(f"Could not execute whisper.cpp: {exc}") from exc

    if proc.returncode != 0:
        raise TranscriptionError(
            f"whisper.cpp exited with code {proc.returncode}. "
            f"{_tail(proc.stderr)}"
        )

    json_path = output_prefix.with_suffix(".json")
    if not json_path.is_file():
        raise TranscriptionError(
            "whisper.cpp did not produce JSON output. Check the model file "
            "and that the input contains an audio stream."
        )

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TranscriptionError("whisper.cpp produced unparseable JSON.") from exc

    return parse_whisper_json(data, model_name=str(cfg.model_path))


def parse_whisper_json(
    data: dict, *, model_name: str | None = None
) -> TranscriptionResult:
    """Convert whisper.cpp JSON output into a TranscriptionResult.

    Handles both segment-level (``-oj``) and full (``-ojf``) output. Missing or
    malformed entries are skipped rather than crashing.
    """
    language = None
    if isinstance(data.get("result"), dict):
        language = data["result"].get("language")

    raw_segments = data.get("transcription")
    if not isinstance(raw_segments, list):
        raw_segments = []

    segments: list[TranscriptSegment] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        start, end = _segment_times(item)
        if start is None or end is None:
            continue
        if end < start:
            continue
        text = str(item.get("text", "")).strip()
        words = _parse_words(item.get("tokens"))
        segments.append(
            TranscriptSegment(start=start, end=end, text=text, words=words)
        )

    return TranscriptionResult(
        language=language, segments=tuple(segments), model=model_name
    )


def _segment_times(item: dict) -> tuple[float | None, float | None]:
    offsets = item.get("offsets")
    if isinstance(offsets, dict):
        start = _ms_to_seconds(offsets.get("from"))
        end = _ms_to_seconds(offsets.get("to"))
        if start is not None and end is not None:
            return start, end

    timestamps = item.get("timestamps")
    if isinstance(timestamps, dict):
        return (
            _parse_timestamp(timestamps.get("from")),
            _parse_timestamp(timestamps.get("to")),
        )
    return None, None


def _parse_words(tokens: object) -> tuple[TranscriptWord, ...]:
    """Group whisper.cpp tokens into word-level timestamps when available."""
    if not isinstance(tokens, list):
        return ()

    words: list[TranscriptWord] = []
    current_text = ""
    current_start: float | None = None
    current_end: float | None = None

    def flush() -> None:
        nonlocal current_text, current_start, current_end
        cleaned = current_text.strip()
        if cleaned and current_start is not None and current_end is not None:
            words.append(
                TranscriptWord(start=current_start, end=current_end, text=cleaned)
            )
        current_text, current_start, current_end = "", None, None

    for token in tokens:
        if not isinstance(token, dict):
            continue
        text = str(token.get("text", ""))
        if not text or _is_special_token(text):
            continue

        start, end = _segment_times(token)
        begins_word = text[:1].isspace()
        if begins_word and current_text.strip():
            flush()
        if current_start is None and start is not None:
            current_start = start
        if end is not None:
            current_end = end
        current_text += text

    flush()
    return tuple(words)


_SPECIAL_TOKEN_RE = re.compile(r"^\[_.*\]$|^<\|.*\|>$")


def _is_special_token(text: str) -> bool:
    stripped = text.strip()
    return bool(_SPECIAL_TOKEN_RE.match(stripped))


def _validate_audio_input(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise InvalidMediaError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise InvalidMediaError(f"Audio file is empty: {path}")
    if path.suffix.lower() not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise InvalidMediaError(
            f"Unsupported audio type {path.suffix!r}. Allowed: {allowed}."
        )


def _ms_to_seconds(value: object) -> float | None:
    try:
        return round(float(value) / 1000.0, 3)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


_TIMESTAMP_RE = re.compile(
    r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*$"
)


def _parse_timestamp(value: object) -> float | None:
    """Parse an ``HH:MM:SS,mmm`` timestamp into seconds."""
    if not isinstance(value, str):
        return None
    match = _TIMESTAMP_RE.match(value)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4).ljust(3, "0"))
    return round(hours * 3600 + minutes * 60 + seconds + millis / 1000.0, 3)


def _as_positive_float(raw: str, default: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _as_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _tail(text: str | None, limit: int = 400) -> str:
    if not text:
        return ""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[-limit:]
