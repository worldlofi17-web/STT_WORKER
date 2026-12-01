import math
import wave

import numpy as np
import pytest

import faster_whisper.vad as fvad

import main


def write_wav(path, audio, sr=16000, channels=1):
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)
    if channels == 2:
        if pcm.ndim == 1:
            pcm = np.column_stack([pcm, pcm]).reshape(-1)
        else:
            pcm = np.column_stack([pcm[0], pcm[1]]).reshape(-1)
    else:
        pcm = pcm.reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def make_speech_like(total_sec=5.0, bursts=((1.0, 2.5), (3.5, 4.5)), sr=16000, amp=0.2):
    n = int(total_sec * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    for start, end in bursts:
        s = max(0, int(start * sr))
        e = min(n, int(end * sr))
        if e > s:
            audio[s:e] = amp * np.sin(2 * math.pi * 180 * t[s:e])
            audio[s:e] += 0.05 * rng.standard_normal(e - s).astype(np.float32)
    return audio


def make_hold_music(total_sec=6.0, sr=16000):
    n = int(total_sec * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    notes = [523.25, 659.25, 783.99, 659.25, 523.25, 392.0]
    for index, freq in enumerate(notes):
        s = int(index * (total_sec / len(notes)) * sr)
        e = int((index + 1) * (total_sec / len(notes)) * sr)
        audio[s:e] = 0.12 * np.sin(2 * math.pi * freq * t[s:e])
    return audio


class EnergyVadModel:
    def __init__(self, rms_threshold=0.03):
        self.rms_threshold = rms_threshold

    def __call__(self, audio):
        windows = len(audio) // 512
        probabilities = []
        for index in range(windows):
            window = audio[index * 512 : (index + 1) * 512]
            rms = float(np.sqrt(np.mean(np.square(window))))
            probabilities.append(1.0 if rms > self.rms_threshold else 0.0)
        return np.asarray(probabilities, dtype=np.float32)


@pytest.fixture
def fake_silero(monkeypatch):
    def install(model=None):
        model = model or EnergyVadModel()
        monkeypatch.setattr(fvad, "get_vad_model", lambda: model)
        return model

    return install


def test_decode_silence_to_16k_mono_float(tmp_path):
    path = tmp_path / "silence.wav"
    write_wav(path, np.zeros(32000, dtype=np.float32))
    pcm, info = main.decode_audio_pcm(str(path))
    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert pcm.size == 32000
    assert float(np.max(np.abs(pcm))) == 0.0
    assert info["decoded_sample_rate"] == 16000
    assert info["decoded_channels"] == 1
    assert info["original_channels"] == 1
    assert info["duration_seconds"] == 2.0


def test_decode_stereo_preserves_channel_info_and_selects_dominant_channel(tmp_path):
    sr = 44100
    n = sr * 2
    t = np.arange(n) / sr
    left = 0.25 * np.sin(2 * math.pi * 220 * t)
    right = np.zeros(n, dtype=np.float32)
    path = tmp_path / "stereo.wav"
    write_wav(path, [left, right], sr=sr, channels=2)

    pcm, info = main.decode_audio_pcm(str(path))
    assert info["original_channels"] == 2
    assert info["original_sample_rate"] == sr
    assert info["mono_source"] == "left"
    assert info["channel_energies"]["left_rms"] > info["channel_energies"]["right_rms"]
    assert abs(pcm.size - 2 * 16000) <= 100
    assert float(np.max(np.abs(pcm))) <= 1.0


def test_decode_equal_stereo_channels_are_mixed(tmp_path):
    sr = 16000
    n = sr
    tone = 0.2 * np.sin(2 * math.pi * 200 * np.arange(n) / sr)
    path = tmp_path / "stereo_equal.wav"
    write_wav(path, [tone, tone], sr=sr, channels=2)
    _pcm, info = main.decode_audio_pcm(str(path))
    assert info["mono_source"] == "mixed"
    assert info["channel_energies"]["left_rms"] == info["channel_energies"]["right_rms"]


def test_speech_like_audio_produces_speech_intervals(tmp_path, fake_silero):
    fake_silero()
    path = tmp_path / "speech.wav"
    write_wav(path, make_speech_like(total_sec=5.0))
    intervals = main.extract_vad_intervals(str(path), 5.0)
    assert intervals
    assert intervals[0][0] < 1.2
    assert max(end for _start, end in intervals) > 4.0
    for start, end in intervals:
        assert 0.0 <= start <= end <= 5.0


def test_silence_reports_zero_speech(tmp_path, fake_silero):
    fake_silero()
    path = tmp_path / "silence_vad.wav"
    write_wav(path, np.zeros(4 * 16000, dtype=np.float32))
    metrics, vad = main.analyze_audio(str(path), 4.0, [])
    assert vad["zero_speech_detected"] is True
    assert vad["speech_segments_count"] == 0
    assert metrics["speech_duration_seconds"] == 0.0
    assert metrics["non_speech_duration_seconds"] == 4.0
    assert vad["non_speech_segments"][0]["duration"] == 4.0


def test_hold_music_is_decoded_and_analyzed_without_crashing(tmp_path, fake_silero):
    fake_silero(EnergyVadModel(rms_threshold=0.5))
    path = tmp_path / "hold_music.wav"
    write_wav(path, make_hold_music(total_sec=6.0))
    pcm, info = main.decode_audio_pcm(str(path))
    assert pcm.size == 6 * 16000
    assert info["duration_seconds"] == 6.0
    metrics, vad = main.analyze_audio(pcm, 6.0, [])
    assert metrics["duration_seconds"] == 6.0
    assert metrics["speech_duration_seconds"] + metrics["non_speech_duration_seconds"] == 6.0
    assert "parameters" in vad


def test_int16_pcm_is_normalized_before_vad(monkeypatch):
    captured = {}

    def fake_get_speech_timestamps(audio, **kwargs):
        captured["audio"] = audio
        return []

    monkeypatch.setattr(main, "get_speech_timestamps", fake_get_speech_timestamps)
    pcm = (np.ones(1600, dtype=np.int16) * 16384)
    main.extract_vad_intervals(pcm, 0.1)
    assert captured["audio"].dtype == np.float32
    assert float(np.max(captured["audio"])) == pytest.approx(0.5, abs=1e-4)


def test_mixed_hindi_english_segments_are_preserved(tmp_path, fake_silero):
    fake_silero()
    path = tmp_path / "mixed.wav"
    write_wav(path, make_speech_like(total_sec=6.0, bursts=((0.5, 2.5), (3.0, 5.5))))
    segments = [
        {"start": 0.5, "end": 2.5, "text": "नमस्ते मैं ठीक हूँ", "avg_logprob": -0.2, "words": []},
        {"start": 3.0, "end": 5.5, "text": "thank you for calling support", "avg_logprob": -0.2, "words": []},
    ]
    segments = main.apply_quality_flags(segments, 6.0)
    assert [segment["text"] for segment in segments] == [
        "नमस्ते मैं ठीक हूँ",
        "thank you for calling support",
    ]
    assert all(segment["needs_review"] is False for segment in segments)
