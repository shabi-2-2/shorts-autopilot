"""Tests for whisper.cpp transcription. No real CLI invocation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.services import transcription as tr
from app.services.transcription import (
    InvalidMediaError,
    TranscriptionError,
    TranscriptionTimeoutError,
    WhisperConfig,
    WhisperModelMissingError,
    WhisperNotInstalledError,
    parse_whisper_json,
    resolve_whisper_config,
    transcribe,
)


# --- Configuration -------------------------------------------------------


def test_missing_cli_raises(monkeypatch) -> None:
    monkeypatch.delenv("WHISPER_CLI_PATH", raising=False)
    monkeypatch.setattr(tr.shutil, "which", lambda name: None)
    with pytest.raises(WhisperNotInstalledError) as exc:
        resolve_whisper_config()
    assert "install" in str(exc.value).lower()


def test_cli_override_missing_file_raises(monkeypatch) -> None:
    monkeypatch.setenv("WHISPER_CLI_PATH", "/no/such/whisper-cli")
    with pytest.raises(WhisperNotInstalledError):
        resolve_whisper_config()


def test_missing_model_raises(monkeypatch) -> None:
    monkeypatch.setenv("WHISPER_CLI_PATH", "/bin/echo")
    monkeypatch.delenv("WHISPER_MODEL_PATH", raising=False)
    with pytest.raises(WhisperModelMissingError) as exc:
        resolve_whisper_config()
    # Must not imply an automatic download will happen.
    assert "manually" in str(exc.value).lower()


def test_model_path_not_a_file_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WHISPER_CLI_PATH", "/bin/echo")
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(tmp_path / "missing.bin"))
    with pytest.raises(WhisperModelMissingError):
        resolve_whisper_config()


def test_nonexistent_relative_model_path_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WHISPER_CLI_PATH", "/bin/echo")
    monkeypatch.setenv("WHISPER_MODEL_PATH", "models/nonexistent.bin")
    monkeypatch.setattr(tr, "PROJECT_ROOT", tmp_path)
    with pytest.raises(WhisperModelMissingError):
        resolve_whisper_config()


def test_directory_model_path_raises(monkeypatch, tmp_path: Path) -> None:
    dir_path = tmp_path / "model_dir"
    dir_path.mkdir()
    monkeypatch.setenv("WHISPER_CLI_PATH", "/bin/echo")
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(dir_path))
    with pytest.raises(WhisperModelMissingError):
        resolve_whisper_config()


def test_resolve_config_valid_relative_path(monkeypatch, tmp_path: Path) -> None:
    fake_cli = tmp_path / "whisper-cli"
    fake_cli.write_text("#!/bin/sh\n")
    fake_root = tmp_path / "project_root"
    models_dir = fake_root / "models"
    models_dir.mkdir(parents=True)
    model = models_dir / "ggml-small.en.bin"
    model.write_bytes(b"model data")

    monkeypatch.setenv("WHISPER_CLI_PATH", str(fake_cli))
    monkeypatch.setenv("WHISPER_MODEL_PATH", "models/ggml-small.en.bin")
    monkeypatch.setattr(tr, "PROJECT_ROOT", fake_root)

    cfg = resolve_whisper_config()
    assert cfg.model_path == model
    assert cfg.model_path.is_file()
    assert cfg.model_path.is_absolute()


def test_resolve_config_valid_absolute_path(monkeypatch, tmp_path: Path) -> None:
    fake_cli = tmp_path / "whisper-cli"
    fake_cli.write_text("#!/bin/sh\n")
    model = tmp_path / "custom" / "abs_model.bin"
    model.parent.mkdir()
    model.write_bytes(b"model data")

    monkeypatch.setenv("WHISPER_CLI_PATH", str(fake_cli))
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))

    cfg = resolve_whisper_config()
    assert cfg.model_path == model
    assert cfg.model_path.is_file()
    assert cfg.model_path.is_absolute()


def test_resolve_config_happy_path(monkeypatch, tmp_path: Path) -> None:
    cli = tmp_path / "whisper-cli"
    cli.write_text("#!/bin/sh\n")
    model = tmp_path / "ggml-base.en.bin"
    model.write_bytes(b"model")
    monkeypatch.setenv("WHISPER_CLI_PATH", str(cli))
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))
    monkeypatch.setenv("WHISPER_LANGUAGE", "en")
    monkeypatch.setenv("WHISPER_WORD_TIMESTAMPS", "true")

    cfg = resolve_whisper_config()
    assert cfg.cli_path == str(cli)
    assert cfg.model_path == model
    assert cfg.language == "en"
    assert cfg.word_timestamps is True


# --- Input validation ----------------------------------------------------


def test_missing_audio_raises() -> None:
    cfg = WhisperConfig(cli_path="/bin/echo", model_path=Path("/tmp/x.bin"))
    with pytest.raises(InvalidMediaError):
        transcribe("/no/such/audio.wav", config=cfg)


def test_unsupported_audio_extension_raises(tmp_path: Path) -> None:
    bad = tmp_path / "sound.txt"
    bad.write_text("nope")
    cfg = WhisperConfig(cli_path="/bin/echo", model_path=tmp_path / "m.bin")
    with pytest.raises(InvalidMediaError):
        transcribe(bad, config=cfg)


def test_empty_audio_raises(tmp_path: Path) -> None:
    empty = tmp_path / "audio.wav"
    empty.write_bytes(b"")
    cfg = WhisperConfig(cli_path="/bin/echo", model_path=tmp_path / "m.bin")
    with pytest.raises(InvalidMediaError):
        transcribe(empty, config=cfg)


# --- Execution -----------------------------------------------------------


def _make_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF....WAVE")
    cli = tmp_path / "whisper-cli"
    cli.write_text("#!/bin/sh\n")
    model = tmp_path / "ggml-base.en.bin"
    model.write_bytes(b"model")
    return audio, cli, model


WHISPER_JSON = {
    "result": {"language": "en"},
    "transcription": [
        {
            "timestamps": {"from": "00:00:00,000", "to": "00:00:02,500"},
            "offsets": {"from": 0, "to": 2500},
            "text": " Hello world.",
        },
        {
            "offsets": {"from": 2500, "to": 5000},
            "text": " This is a test.",
        },
    ],
}


def test_transcribe_success(monkeypatch, tmp_path: Path) -> None:
    audio, cli, model = _make_inputs(tmp_path)
    cfg = WhisperConfig(cli_path=str(cli), model_path=model)

    def fake_run(cmd, **kwargs):
        # Emulate whisper.cpp writing <prefix>.json next to -of value.
        prefix = Path(cmd[cmd.index("-of") + 1])
        prefix.with_suffix(".json").write_text(json.dumps(WHISPER_JSON))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    result = transcribe(audio, config=cfg, work_dir=tmp_path)

    assert result.language == "en"
    assert len(result.segments) == 2
    assert result.segments[0].start == 0.0
    assert result.segments[0].end == 2.5
    assert result.duration == 5.0
    assert "Hello world." in result.as_text()


def test_transcribe_nonzero_exit_raises(monkeypatch, tmp_path: Path) -> None:
    audio, cli, model = _make_inputs(tmp_path)
    cfg = WhisperConfig(cli_path=str(cli), model_path=model)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="model load failed")

    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    with pytest.raises(TranscriptionError) as exc:
        transcribe(audio, config=cfg, work_dir=tmp_path)
    assert "model load failed" in str(exc.value)


def test_transcribe_timeout_raises(monkeypatch, tmp_path: Path) -> None:
    audio, cli, model = _make_inputs(tmp_path)
    cfg = WhisperConfig(cli_path=str(cli), model_path=model, timeout_seconds=1)

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd="whisper-cli", timeout=1)

    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    with pytest.raises(TranscriptionTimeoutError):
        transcribe(audio, config=cfg, work_dir=tmp_path)


def test_transcribe_missing_json_output_raises(monkeypatch, tmp_path: Path) -> None:
    audio, cli, model = _make_inputs(tmp_path)
    cfg = WhisperConfig(cli_path=str(cli), model_path=model)

    monkeypatch.setattr(
        tr.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    with pytest.raises(TranscriptionError):
        transcribe(audio, config=cfg, work_dir=tmp_path)


def test_transcribe_uses_argument_list_without_shell(monkeypatch, tmp_path: Path) -> None:
    audio, cli, model = _make_inputs(tmp_path)
    cfg = WhisperConfig(cli_path=str(cli), model_path=model)
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["shell"] = kwargs.get("shell", False)
        prefix = Path(cmd[cmd.index("-of") + 1])
        prefix.with_suffix(".json").write_text(json.dumps(WHISPER_JSON))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    transcribe(audio, config=cfg, work_dir=tmp_path)

    assert isinstance(captured["cmd"], list)
    assert captured["shell"] is False
    assert captured["cmd"][0] == str(cli)
    assert "-oj" in captured["cmd"]


# --- JSON parsing --------------------------------------------------------


def test_parse_uses_offsets_in_milliseconds() -> None:
    result = parse_whisper_json(WHISPER_JSON)
    assert result.segments[0].start == 0.0
    assert result.segments[1].start == 2.5
    assert result.segments[1].end == 5.0


def test_parse_falls_back_to_timestamp_strings() -> None:
    data = {
        "result": {"language": "en"},
        "transcription": [
            {"timestamps": {"from": "00:00:01,000", "to": "00:00:03,250"}, "text": "Ok."}
        ],
    }
    result = parse_whisper_json(data)
    assert result.segments[0].start == 1.0
    assert result.segments[0].end == 3.25


def test_parse_skips_malformed_segments() -> None:
    data = {
        "transcription": [
            {"offsets": {"from": 0}, "text": "missing end"},
            "not a dict",
            {"offsets": {"from": 0, "to": 1000}, "text": " good "},
        ]
    }
    result = parse_whisper_json(data)
    assert len(result.segments) == 1
    assert result.segments[0].text == "good"


def test_parse_empty_transcription_is_ok() -> None:
    result = parse_whisper_json({"result": {"language": "en"}, "transcription": []})
    assert result.segments == ()
    assert result.duration == 0.0


def test_parse_word_timestamps_from_tokens() -> None:
    data = {
        "transcription": [
            {
                "offsets": {"from": 0, "to": 1000},
                "text": " Hello world",
                "tokens": [
                    {"text": " Hello", "offsets": {"from": 0, "to": 400}},
                    {"text": " world", "offsets": {"from": 400, "to": 1000}},
                    {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
                ],
            }
        ]
    }
    result = parse_whisper_json(data)
    words = result.segments[0].words
    assert [w.text for w in words] == ["Hello", "world"]
    assert words[0].start == 0.0
    assert words[1].end == 1.0


def test_parse_handles_missing_transcription_key() -> None:
    result = parse_whisper_json({})
    assert result.segments == ()
