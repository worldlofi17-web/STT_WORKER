from fastapi.testclient import TestClient
import pytest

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


def test_make_storage_payload_strips_query():
    payload = main.make_storage_payload(
        {
            "call_id": "c1",
            "status": "completed",
            "transcript": "hi",
            "segments": [],
            "vad": {},
            "audio_metrics": {"duration_seconds": 1.0},
            "processing_time_seconds": 0.1,
        },
        "https://example.com/audio.mp3?token=secret#frag",
    )
    assert payload["recording_url"] == "https://example.com/audio.mp3"
    assert "token=secret" not in payload["recording_reference"]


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
