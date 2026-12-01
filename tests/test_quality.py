import numpy as np
import pytest

import main


class FakeSegment:
    def __init__(self, start, end, text, avg_logprob=-0.2, no_speech_prob=0.1, compression_ratio=1.2):
        self.start = start
        self.end = end
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob
        self.compression_ratio = compression_ratio
        self.words = []


class FakeInfo:
    def __init__(self, language="hi", language_probability=0.9):
        self.language = language
        self.language_probability = language_probability


class FakeModel:
    def __init__(self, segments, info):
        self._segments = segments
        self._info = info
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        return iter(self._segments), self._info


def segment(text, start=0.0, end=1.0, **kwargs):
    data = {"start": start, "end": end, "text": text, "words": []}
    data.update(kwargs)
    return data


@pytest.mark.parametrize(
    "text",
    [
        "पाई पाई पाई",
        "पु़ पु़ पु़",
        "thank you thank you thank you",
        "yes yes yes yes yes",
    ],
)
def test_repetitive_hallucinations_are_flagged(text):
    reasons = main.segment_review_reasons(segment(text), 10.0)
    assert "repetitive_hallucination" in reasons


@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते, मैं ठीक हूँ।",
        "ज़रूर, हम आपकी मदद करेंगे।",
        "hello, how can I help you today?",
        "मैं English और Hindi दोनों बोलता हूँ।",
    ],
)
def test_normal_hindi_english_and_mixed_text_is_not_flagged(text):
    reasons = main.segment_review_reasons(segment(text), 10.0)
    assert reasons == []


def test_invalid_unicode_is_flagged():
    reasons = main.segment_review_reasons(segment("hello \ufffd world"), 10.0)
    assert "replacement_character" in reasons
    reasons = main.segment_review_reasons(segment("hello\x07world"), 10.0)
    assert "control_character" in reasons


def test_suspicious_timestamps_are_flagged():
    assert "non_positive_segment_duration" in main.suspicious_timestamp_reasons(
        segment("hello", start=2.0, end=2.0), 10.0
    )
    assert "negative_segment_timestamp" in main.suspicious_timestamp_reasons(
        segment("hello", start=-1.0, end=1.0), 10.0
    )
    assert "segment_timestamp_beyond_audio" in main.suspicious_timestamp_reasons(
        segment("hello", start=11.0, end=12.0), 10.0
    )
    assert "invalid_word_timestamp" in main.suspicious_timestamp_reasons(
        segment("hello", words=[{"word": "hello", "start": 2.0, "end": 1.0}]),
        10.0,
    )


def test_low_confidence_and_no_speech_probability_are_flagged():
    reasons = main.segment_review_reasons(
        segment("maybe text", avg_logprob=-1.5, no_speech_prob=0.9), 10.0
    )
    assert "low_confidence" in reasons
    assert "possible_non_speech" in reasons


def test_high_compression_ratio_is_flagged():
    reasons = main.segment_review_reasons(segment("hello", compression_ratio=3.0), 10.0)
    assert "high_compression_ratio" in reasons


def test_apply_quality_flags_sets_needs_review():
    segments = [
        segment("good text", start=0.0, end=1.0),
        segment("पाई पाई पाई", start=1.0, end=2.0),
    ]
    result = main.apply_quality_flags(segments, 5.0)
    assert result[0]["needs_review"] is False
    assert result[1]["needs_review"] is True
    assert "repetitive_hallucination" in result[1]["review_reasons"]


def test_zero_speech_with_transcript_is_inconsistent_and_flagged():
    segments = [segment("क्षमा करें", start=0.0, end=2.0)]
    segments = main.apply_quality_flags(segments, 155.81)
    metrics = {"word_count": 2, "speech_duration_seconds": 0.0}
    vad = {"zero_speech_detected": True}
    quality = main.build_quality(segments, metrics, vad, FakeInfo())
    assert quality["inconsistent"] is True
    assert quality["needs_review"] is True
    assert "vad_zero_speech_but_transcript_present" in quality["warnings"]
    assert segments[0]["needs_review"] is True
    assert "vad_transcript_inconsistency" in segments[0]["review_reasons"]


def test_reported_zero_speech_hallucination_is_flagged(monkeypatch):
    duration = 155.81
    monkeypatch.setattr(main, "extract_vad_intervals", lambda *_args, **_kwargs: [])
    segments = main.apply_quality_flags(
        [
            segment("पाई पाई पाई", start=10.0, end=12.0),
            segment("पु़ पु़ पु़", start=20.0, end=22.0),
        ],
        duration,
    )
    metrics, vad = main.analyze_audio(
        np.zeros(int(duration * 16000), dtype=np.float32), duration, segments
    )
    quality = main.build_quality(segments, metrics, vad, FakeInfo(language="hi"))

    assert metrics["speech_duration_seconds"] == 0.0
    assert metrics["non_speech_percentage"] == 100.0
    assert vad["zero_speech_detected"] is True
    assert quality["inconsistent"] is True
    assert quality["result_status"] == "inconsistent"
    assert quality["needs_review"] is True
    assert all(item["needs_review"] is True for item in segments)


def test_quality_not_inconsistent_when_speech_and_transcript_exist():
    segments = main.apply_quality_flags([segment("hello", start=0.0, end=1.0)], 5.0)
    quality = main.build_quality(
        segments,
        {"word_count": 1, "speech_duration_seconds": 1.0},
        {"zero_speech_detected": False},
        FakeInfo(language_probability=0.9),
    )
    assert quality["inconsistent"] is False
    assert quality["needs_review"] is False


def test_low_language_confidence_warning():
    quality = main.build_quality(
        [],
        {"word_count": 0, "speech_duration_seconds": 0.0},
        {"zero_speech_detected": True},
        FakeInfo(language_probability=0.2),
    )
    assert "low_language_detection_confidence" in quality["warnings"]
    assert "empty_transcript" in quality["warnings"]


def test_transcribe_uses_configurable_settings_and_auto_language(monkeypatch):
    fake_model = FakeModel(
        [FakeSegment(0.0, 1.0, "नमस्ते hello", no_speech_prob=0.05, compression_ratio=1.1)],
        FakeInfo(language="hi", language_probability=0.8),
    )
    monkeypatch.setattr(main, "_load_model", lambda: fake_model)

    rows, info = main.transcribe_audio(np.zeros(16000, dtype=np.float32), None)

    kwargs = fake_model.kwargs
    assert kwargs["language"] is None
    assert kwargs["task"] == "transcribe"
    assert kwargs["beam_size"] == main.BEAM_SIZE
    assert kwargs["temperature"] == 0.0
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["vad_filter"] is True
    assert kwargs["word_timestamps"] is True
    assert kwargs["no_speech_threshold"] == 0.6
    assert kwargs["compression_ratio_threshold"] == 2.4
    assert kwargs["log_prob_threshold"] == -1.0
    assert kwargs["repetition_penalty"] == 1.1
    assert isinstance(kwargs["vad_parameters"], main.VadOptions)
    assert info.language == "hi"
    assert rows[0]["text"] == "नमस्ते hello"
    assert rows[0]["no_speech_prob"] == 0.05
    assert rows[0]["compression_ratio"] == 1.1


def test_transcribe_respects_explicit_language(monkeypatch):
    fake_model = FakeModel([FakeSegment(0.0, 1.0, "hello")], FakeInfo(language="en"))
    monkeypatch.setattr(main, "_load_model", lambda: fake_model)
    main.transcribe_audio(np.zeros(16000, dtype=np.float32), "English")
    assert fake_model.kwargs["language"] == "en"


@pytest.mark.parametrize(
    "requested,expected",
    [
        (None, None),
        ("", None),
        ("auto", None),
        ("Automatic", None),
        ("hindi", "hi"),
        ("Hindi", "hi"),
        ("en", "en"),
        ("english", "en"),
        ("hi-IN", "hi"),
        ("en_IN", "en"),
        ("hinglish", None),
        ("mixed", None),
        ("not-a-language", None),
    ],
)
def test_normalize_language(requested, expected):
    assert main.normalize_language(requested) == expected
