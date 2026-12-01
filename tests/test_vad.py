import math
import wave

import numpy as np

import main


def make_wav(path, sr=16000, segments_sec=None, total_sec=6.0):
    segments_sec = segments_sec or []
    n = int(total_sec * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    for s, e in segments_sec:
        s_i = max(0, int(s * sr))
        e_i = min(n, int(e * sr))
        if e_i > s_i:
            audio[s_i:e_i] += 0.15 * np.sin(2 * math.pi * 220 * t[s_i:e_i])
            audio[s_i:e_i] += 0.05 * rng.standard_normal(e_i - s_i).astype(np.float32)
    audio = np.clip(audio, -1, 1)
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_merge_intervals_overlap():
    merged = main.merge_intervals([(0, 2), (1.5, 3), (4, 5)])
    assert merged == [(0.0, 3.0), (4.0, 5.0)]


def test_complement():
    comp = main.intervals_complement([(1, 2), (3, 4)], 5)
    assert comp == [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]


def test_vad_calculations_with_known_intervals(monkeypatch, tmp_path):
    wav = tmp_path / "dummy.wav"
    make_wav(wav, segments_sec=[], total_sec=120.0)
    monkeypatch.setattr(main, "extract_vad_intervals", lambda *_: [(0.0, 45.0), (70.0, 120.0)])
    segments = [{"text": "one two three four five", "avg_logprob": -0.2, "needs_review": False}]
    metrics, vad = main.analyze_audio(str(wav), 120.0, segments)
    assert metrics["duration_seconds"] == 120.0
    assert metrics["speech_duration_seconds"] == 95.0
    assert metrics["non_speech_duration_seconds"] == 25.0
    assert metrics["speech_percentage"] == 79.17
    assert metrics["non_speech_percentage"] == 20.83
    assert metrics["word_count"] == 5
    assert metrics["words_per_minute"] == round(5 / (95 / 60), 2)
    assert vad["longest_non_speech_seconds"] == 25.0
    assert vad["non_speech_count_over_3_seconds"] == 1
    assert vad["non_speech_count_over_5_seconds"] == 1
    assert vad["non_speech_count_over_10_seconds"] == 1
    assert vad["non_speech_segments"] == [{"start": 45.0, "end": 70.0, "duration": 25.0}]


def test_vad_actual_extraction_runs(tmp_path):
    wav = tmp_path / "synthetic.wav"
    make_wav(wav, segments_sec=[(1.0, 2.5), (3.5, 5.0)], total_sec=6.0)
    intervals = main.extract_vad_intervals(str(wav), 6.0)
    assert isinstance(intervals, list)
    for s, e in intervals:
        assert 0.0 <= s <= e <= 6.0


def test_empty_audio_metrics(monkeypatch, tmp_path):
    wav = tmp_path / "empty.wav"
    make_wav(wav, segments_sec=[], total_sec=2.0)
    monkeypatch.setattr(main, "extract_vad_intervals", lambda *_: [])
    metrics, vad = main.analyze_audio(str(wav), 2.0, [])
    assert metrics["duration_seconds"] == 2.0
    assert metrics["speech_duration_seconds"] == 0.0
    assert metrics["non_speech_duration_seconds"] == 2.0
    assert metrics["word_count"] == 0
    assert vad["speech_segments"] == []
    assert vad["non_speech_segments"][0]["duration"] == 2.0


def test_storage_payload_marks_review():
    payload = main.make_storage_payload(
        {
            "call_id": "c1",
            "status": "completed",
            "transcript": "hi",
            "segments": [{"needs_review": True, "text": "hi"}],
            "vad": {},
            "audio_metrics": {"duration_seconds": 1.0},
            "processing_time_seconds": 0.1,
        },
        "https://example.com/audio.mp3?token=secret",
    )
    assert payload["needs_review"] is True
    assert payload["quality"]["low_confidence_segments"] == 1
    assert payload["recording_url"] == "https://example.com/audio.mp3"
