import numpy as np
import pytest
from fastapi.testclient import TestClient

import main


def test_transcribe_requires_url(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "test")
    client = TestClient(main.app)
    r = client.post("/transcribe", json={}, headers={"x-api-key": "test"})
    assert r.status_code == 422


def test_transcribe_rejects_bad_auth(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "secret")
    client = TestClient(main.app)
    r = client.post("/transcribe", json={"recording_url": "https://example.com/a.wav"}, headers={"x-api-key": "wrong"})
    assert r.status_code == 401


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(main, "_model", object())
    monkeypatch.setattr(main, "_model_error", None)
    client = TestClient(main.app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "running"
    assert "model_ready" in body


def test_accepts_public_http_https_and_signed_urls(monkeypatch):
    monkeypatch.setattr(main, "resolve_public_ips", lambda host: ["93.184.216.34"])
    h, ips, _ = main.validate_url("https://example.com/audio?token=abc&sig=123")
    assert h == "example.com"
    assert ips == ["93.184.216.34"]
    h, ips, _ = main.validate_url("http://example.com/no-extension?X-Amz-Signature=abc")
    assert h == "example.com"


def test_rejects_private_and_metadata_urls(monkeypatch):
    for bad in [
        "http://localhost/a.wav",
        "http://127.0.0.1/a.wav",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/a.wav",
        "http://192.168.1.2/a.wav",
        "http://[::1]/a.wav",
    ]:
        with pytest.raises(Exception) as ei:
            main.validate_url(bad)
        assert getattr(ei.value, "status_code", None) == 400


def test_rejects_unsupported_scheme():
    with pytest.raises(Exception) as ei:
        main.validate_url("file:///etc/passwd")
    assert ei.value.status_code == 400


def test_transcriptions_unavailable_in_stateless_mode(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "test")
    client = TestClient(main.app)
    r = client.get("/transcriptions/abc", headers={"x-api-key": "test"})
    assert r.status_code == 503
    assert "stateless" in r.json()["detail"].lower()


def test_allowed_models_include_tiny_and_base():
    assert "tiny" in main.ALLOWED_MODELS
    assert "base" in main.ALLOWED_MODELS


def test_transcribe_stateless_no_database(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "test")
    monkeypatch.setattr(main, "_model", object())
    monkeypatch.setattr(main, "_model_error", None)
    monkeypatch.setattr(main, "safe_download", lambda url, path: open(path, "wb").write(b"RIFF"))
    monkeypatch.setattr(
        main,
        "decode_audio_pcm",
        lambda p: (
            np.zeros(16000, dtype="float32"),
            {
                "duration_seconds": 1.0,
                "decoded_sample_rate": 16000,
                "decoded_channels": 1,
                "original_channels": 1,
                "original_sample_rate": 16000,
                "codec": "pcm_s16le",
                "channel_layout": "mono",
                "channel_energies": {},
                "mono_source": "mono",
                "container_duration_seconds": 1.0,
            },
        ),
    )

    class Info:
        language = "en"
        language_probability = 0.99

    monkeypatch.setattr(main, "transcribe_audio", lambda p, lang: ([{"start": 0.0, "end": 1.0, "speaker": "unknown", "text": "hello", "avg_logprob": -0.1, "needs_review": False, "words": []}], Info()))
    monkeypatch.setattr(main, "analyze_audio", lambda p, d, s: ({"duration_seconds": 1.0, "speech_duration_seconds": 1.0, "non_speech_duration_seconds": 0.0, "speech_percentage": 100.0, "non_speech_percentage": 0.0, "word_count": 1, "words_per_minute": 60.0, "initial_non_speech_seconds": 0.0, "final_non_speech_seconds": 0.0}, {"speech_segments": [], "non_speech_segments": [], "longest_non_speech_seconds": 0.0, "non_speech_count_over_3_seconds": 0, "non_speech_count_over_5_seconds": 0, "non_speech_count_over_10_seconds": 0}))
    client = TestClient(main.app)
    r = client.post("/transcribe", json={"recording_url": "https://example.com/a.wav", "language": None}, headers={"x-api-key": "test"})
    assert r.status_code == 200
    body = r.json()
    assert body["database_saved"] is False
    assert body["status"] == "completed"
    assert body["transcript"] == "hello"
    assert "segments" in body and "vad" in body and "audio_metrics" in body
    assert body["model"] == main.MODEL
    assert body["audio_info"]["decoded_sample_rate"] == 16000
    assert "parameters" in body["vad"]
    assert "warnings" in body["quality"]
    assert body["processing"]["vad_filter"] is True


def test_transcribe_omitted_language_passes_none(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "test")
    monkeypatch.setattr(main, "_model", object())
    monkeypatch.setattr(main, "_model_error", None)
    monkeypatch.setattr(main, "safe_download", lambda url, path: open(path, "wb").write(b"x"))
    monkeypatch.setattr(
        main,
        "decode_audio_pcm",
        lambda p: (
            np.zeros(16000, dtype="float32"),
            {
                "duration_seconds": 1.0,
                "decoded_sample_rate": 16000,
                "decoded_channels": 1,
                "original_channels": 1,
                "original_sample_rate": 16000,
                "codec": "pcm_s16le",
                "channel_layout": "mono",
                "channel_energies": {},
                "mono_source": "mono",
                "container_duration_seconds": 1.0,
            },
        ),
    )
    seen = {}

    class Info:
        language = "en"
        language_probability = 0.9

    def fake_transcribe(p, lang):
        seen["lang"] = lang
        return ([{"start": 0.0, "end": 1.0, "speaker": "unknown", "text": "hi", "avg_logprob": -0.1, "needs_review": False, "words": []}], Info())

    monkeypatch.setattr(main, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(main, "analyze_audio", lambda p, d, s: ({"duration_seconds": 1.0, "speech_duration_seconds": 1.0, "non_speech_duration_seconds": 0.0, "speech_percentage": 100.0, "non_speech_percentage": 0.0, "word_count": 1, "words_per_minute": 60.0, "initial_non_speech_seconds": 0.0, "final_non_speech_seconds": 0.0}, {"speech_segments": [], "non_speech_segments": [], "longest_non_speech_seconds": 0.0, "non_speech_count_over_3_seconds": 0, "non_speech_count_over_5_seconds": 0, "non_speech_count_over_10_seconds": 0}))
    client = TestClient(main.app)
    r = client.post("/transcribe", json={"recording_url": "https://example.com/a.wav"}, headers={"x-api-key": "test"})
    assert r.status_code == 200
    assert seen["lang"] is None


def test_allows_nat64_with_public_embedded_ipv4():
    allowed, reason = main._classify_ip("64:ff9b::ca9e:fa17")
    assert allowed is True
    assert "nat64" in reason


def test_blocks_nat64_with_private_embedded_ipv4():
    # 64:ff9b::7f00:1 embeds 127.0.0.1
    allowed, reason = main._classify_ip("64:ff9b::7f00:1")
    assert allowed is False
    assert "loopback" in reason


def test_resolve_public_ips_accepts_mixed_public_and_benign_reserved_nat64(monkeypatch):
    def fake_getaddrinfo(host, port, proto=None):
        return [
            (None, None, None, None, ("64:ff9b::ca9e:fa17", 0)),
            (None, None, None, None, ("202.158.250.23", 0)),
        ]
    monkeypatch.setattr(main.socket, "getaddrinfo", fake_getaddrinfo)
    ips = main.resolve_public_ips("ccs.smartping.io")
    assert "202.158.250.23" in ips
    assert "64:ff9b::ca9e:fa17" in ips
    assert ips[0] == "202.158.250.23"


def test_resolve_public_ips_rejects_all_private(monkeypatch):
    def fake_getaddrinfo(host, port, proto=None):
        return [(None, None, None, None, ("10.0.0.1", 0))]
    monkeypatch.setattr(main.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(Exception) as ei:
        main.resolve_public_ips("internal.example")
    assert ei.value.status_code == 400
    assert "Non-public host" in str(ei.value.detail)
