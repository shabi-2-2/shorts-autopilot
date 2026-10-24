"""Phase 6: official YouTube upload-client tests.

The Google client is never imported: a fake service + fake media factory drive
the real resumable/error-handling logic. No network, no uploads.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

from app.services import youtube_auth, youtube_upload
from app.services.youtube_auth import YouTubeDependencyError
from app.services.youtube_upload import (
    ALLOWED_PRIVACY_STATUSES,
    AmbiguousUploadOutcome,
    AuthExpiredError,
    GoogleYouTubeUploader,
    QuotaExceededError,
    UploadConfig,
    UploadRequest,
    YouTubeUploadError,
    build_upload_request,
    build_youtube_service,
    classify_upload_error,
    load_upload_config,
)


# --- fakes ---------------------------------------------------------------------


class _Item:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class _Progress:
    def __init__(self, value: float) -> None:
        self._value = value

    def progress(self) -> float:
        return self._value


class _HttpError(Exception):
    def __init__(self, status: int, reason: str = "", content: bytes = b"") -> None:
        super().__init__(f"HTTP {status} {reason}".strip())
        self.resp = types.SimpleNamespace(status=status)
        self.error_details = [{"reason": reason}] if reason else []
        self.content = content


class _Insert:
    """A scripted stand-in for the resumable insert request."""

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls = 0

    def next_chunk(self) -> tuple[Any, Any]:
        self.calls += 1
        if not self._script:  # pragma: no cover - scripts are exact
            raise AssertionError("next_chunk called more times than scripted")
        step = self._script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, tuple):
            progress, response = step
            return _Progress(progress), response
        return _Progress(1.0), step


class _Videos:
    def __init__(self, insert: _Insert) -> None:
        self._insert = insert
        self.last_kwargs: dict[str, Any] = {}

    def insert(self, **kwargs: Any) -> _Insert:
        self.last_kwargs = kwargs
        return self._insert


class _Service:
    def __init__(self, insert: _Insert) -> None:
        self._videos = _Videos(insert)

    def videos(self) -> _Videos:
        return self._videos


def _media_factory(_path: str, _chunk_size: int) -> Any:
    return object()


def _uploader(script: list[Any], **kwargs: Any) -> tuple[GoogleYouTubeUploader, _Videos]:
    insert = _Insert(script)
    service = _Service(insert)
    sleeps: list[float] = []
    uploader = GoogleYouTubeUploader(
        service,
        media_factory=_media_factory,
        sleep=sleeps.append,
        **kwargs,
    )
    return uploader, service._videos


def _request(tmp_path: Path, **overrides: Any) -> UploadRequest:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"bytes")
    kwargs: dict[str, Any] = {
        "file_path": str(path),
        "title": "A title",
        "description": "A description",
        "tags": ("shorts",),
        "privacy_status": "private",
        "category_id": "22",
        "made_for_kids": False,
    }
    kwargs.update(overrides)
    return UploadRequest(**kwargs)


# --- configuration -------------------------------------------------------------


def test_privacy_defaults_to_private() -> None:
    assert load_upload_config().privacy_status == "private"


def test_public_privacy_is_rejected_by_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(youtube_upload.ENV_PRIVACY_STATUS, "public")
    assert load_upload_config().privacy_status == "private"


def test_unlisted_privacy_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(youtube_upload.ENV_PRIVACY_STATUS, "unlisted")
    assert load_upload_config().privacy_status == "unlisted"


def test_public_is_not_an_allowed_status() -> None:
    assert "public" not in ALLOWED_PRIVACY_STATUSES


# --- request construction ------------------------------------------------------


def test_build_upload_request_maps_fields(tmp_path: Path) -> None:
    item = _Item(
        title="My Short",
        description="Line one.",
        hashtags=("#shorts", "#viral"),
        clip_index=0,
        output_path=str(tmp_path / "clip.mp4"),
    )
    request = build_upload_request(item, config=UploadConfig())
    assert request.title == "My Short"
    assert request.tags == ("shorts", "viral")
    assert "#shorts #viral" in request.description
    assert request.privacy_status == "private"


def test_description_hashtags_are_not_duplicated_at_upload(tmp_path: Path) -> None:
    item = _Item(
        title="My Short",
        description="Two sentences.\n\n#shorts #viral",
        hashtags=("#shorts", "#viral"),
        clip_index=0,
        output_path=str(tmp_path / "clip.mp4"),
    )
    request = build_upload_request(item, config=UploadConfig())
    assert request.description.count("#shorts") == 1
    assert request.description.count("#viral") == 1


def test_only_missing_description_hashtags_are_appended(tmp_path: Path) -> None:
    item = _Item(
        title="My Short",
        description="Two sentences.\n\n#shorts",
        hashtags=("#shorts", "#viral"),
        clip_index=0,
        output_path=str(tmp_path / "clip.mp4"),
    )
    request = build_upload_request(item, config=UploadConfig())
    assert request.description.count("#shorts") == 1
    assert request.description.endswith("#viral")


def test_build_upload_request_refuses_missing_metadata(tmp_path: Path) -> None:
    item = _Item(title="", description=None, hashtags=(), clip_index=3, output_path="x")
    with pytest.raises(YouTubeUploadError):
        build_upload_request(item, config=UploadConfig())


def test_build_upload_request_refuses_empty_description(tmp_path: Path) -> None:
    item = _Item(
        title="A real title",
        description="   ",
        hashtags=(),
        clip_index=0,
        output_path="x",
    )
    with pytest.raises(YouTubeUploadError):
        build_upload_request(item, config=UploadConfig())


def test_build_upload_request_truncates_long_title(tmp_path: Path) -> None:
    item = _Item(
        title="x" * 250,
        description="A description.",
        hashtags=(),
        clip_index=0,
        output_path="x",
    )
    assert len(build_upload_request(item, config=UploadConfig()).title) == 100


def test_build_upload_request_rejects_public(tmp_path: Path) -> None:
    item = _Item(title="t", description=None, hashtags=(), clip_index=0, output_path="x")
    with pytest.raises(YouTubeUploadError):
        build_upload_request(item, privacy_status="public", config=UploadConfig())


def test_tags_are_deduplicated_and_capped() -> None:
    from app.services.youtube_upload import _normalize_tags

    tags = _normalize_tags(("#a", "a", "#b", "", "#B", "#c"))
    assert tags == ("a", "b", "c")


# --- error classification ------------------------------------------------------


def test_classify_quota_auth_and_transient() -> None:
    assert classify_upload_error(_HttpError(403, "quotaExceeded")) == "quota"
    assert classify_upload_error(_HttpError(429)) == "quota"
    assert classify_upload_error(_HttpError(401)) == "auth"
    assert classify_upload_error(_HttpError(503)) == "retriable"
    assert classify_upload_error(ConnectionResetError("reset")) == "retriable"
    assert classify_upload_error(_HttpError(400, "badRequest")) == "permanent"


# --- uploader behaviour --------------------------------------------------------


def test_upload_success_records_video_id(tmp_path: Path) -> None:
    uploader, videos = _uploader([{"id": "abc123", "status": {"uploadStatus": "uploaded"}}])
    result = uploader.upload(_request(tmp_path))
    assert result.video_id == "abc123"
    assert result.upload_status == "uploaded"
    body = videos.last_kwargs["body"]
    assert body["status"]["privacyStatus"] == "private"
    assert body["status"]["selfDeclaredMadeForKids"] is False
    assert body["snippet"]["tags"] == ["shorts"]
    assert videos.last_kwargs["part"] == "snippet,status"


def test_upload_refuses_public_status(tmp_path: Path) -> None:
    uploader, videos = _uploader([{"id": "x"}])
    with pytest.raises(YouTubeUploadError):
        uploader.upload(_request(tmp_path, privacy_status="public"))
    assert videos.last_kwargs == {}  # insert never called


def test_upload_refuses_missing_artifact(tmp_path: Path) -> None:
    uploader, _ = _uploader([{"id": "x"}])
    request = _request(tmp_path)
    Path(request.file_path).unlink()
    with pytest.raises(YouTubeUploadError):
        uploader.upload(request)


def test_upload_quota_error(tmp_path: Path) -> None:
    uploader, _ = _uploader([_HttpError(403, "quotaExceeded")])
    with pytest.raises(QuotaExceededError):
        uploader.upload(_request(tmp_path))


def test_upload_auth_error(tmp_path: Path) -> None:
    uploader, _ = _uploader([_HttpError(401)])
    with pytest.raises(AuthExpiredError):
        uploader.upload(_request(tmp_path))


def test_upload_retries_transient_before_progress_then_succeeds(tmp_path: Path) -> None:
    uploader, _ = _uploader([_HttpError(503), _HttpError(503), {"id": "ok"}])
    result = uploader.upload(_request(tmp_path))
    assert result.video_id == "ok"


def test_upload_clean_failure_before_any_progress(tmp_path: Path) -> None:
    # max_retries=0 so the first transient error is not retried.
    uploader, _ = _uploader([_HttpError(503)], max_retries=0)
    with pytest.raises(YouTubeUploadError) as excinfo:
        uploader.upload(_request(tmp_path))
    assert not isinstance(excinfo.value, AmbiguousUploadOutcome)


def test_upload_ambiguous_after_progress_is_never_retried(tmp_path: Path) -> None:
    insert = _Insert([(0.5, None), _HttpError(503), _HttpError(503)])
    uploader = GoogleYouTubeUploader(
        _Service(insert), media_factory=_media_factory, max_retries=1, sleep=lambda _s: None
    )
    with pytest.raises(AmbiguousUploadOutcome):
        uploader.upload(_request(tmp_path))
    assert insert.calls == 3


def test_upload_without_video_id_is_ambiguous(tmp_path: Path) -> None:
    uploader, _ = _uploader([{"status": {"uploadStatus": "uploaded"}}])
    with pytest.raises(AmbiguousUploadOutcome):
        uploader.upload(_request(tmp_path))


def test_upload_does_not_retry_permanent_error(tmp_path: Path) -> None:
    insert = _Insert([_HttpError(400, "badRequest")])
    uploader = GoogleYouTubeUploader(
        _Service(insert), media_factory=_media_factory, max_retries=5, sleep=lambda _s: None
    )
    with pytest.raises(YouTubeUploadError):
        uploader.upload(_request(tmp_path))
    assert insert.calls == 1


# --- dependency guard ----------------------------------------------------------


def test_build_youtube_service_without_dependencies() -> None:
    if youtube_auth.dependencies_installed():  # pragma: no cover - env dependent
        pytest.skip("official Google libraries are installed")
    with pytest.raises(YouTubeDependencyError):
        build_youtube_service(object())


def test_build_youtube_service_uses_injected_factory() -> None:
    sentinel = object()
    got = build_youtube_service(object(), service_factory=lambda _credentials: sentinel)
    assert got is sentinel
