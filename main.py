import ipaddress
import logging
import math
import os
import re
import secrets
import socket
import tempfile
import threading
import time
import unicodedata
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import av
import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from pydantic import BaseModel, ConfigDict, Field
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.poolmanager import PoolManager

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("stt-worker")

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
ALLOWED_MODELS = {"large-v3", "large-v3-turbo", "medium", "small", "base", "tiny"}
if MODEL not in ALLOWED_MODELS:
    logger.warning("WHISPER_MODEL=%s not in allowed set %s; using as-is", MODEL, sorted(ALLOWED_MODELS))
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
WHISPER_TASK = os.getenv("WHISPER_TASK", "transcribe")
WHISPER_TEMPERATURE = float(os.getenv("WHISPER_TEMPERATURE", "0.0"))
WHISPER_CONDITION_ON_PREVIOUS_TEXT = _env_bool("WHISPER_CONDITION_ON_PREVIOUS_TEXT", False)
WHISPER_VAD_FILTER = _env_bool("WHISPER_VAD_FILTER", True)
WHISPER_WORD_TIMESTAMPS = _env_bool("WHISPER_WORD_TIMESTAMPS", True)
NO_SPEECH_THRESHOLD = float(os.getenv("WHISPER_NO_SPEECH_THRESHOLD", "0.6"))
COMPRESSION_RATIO_THRESHOLD = float(os.getenv("WHISPER_COMPRESSION_RATIO_THRESHOLD", "2.4"))
LOG_PROB_THRESHOLD = float(os.getenv("WHISPER_LOG_PROB_THRESHOLD", "-1.0"))
REPETITION_PENALTY = float(os.getenv("WHISPER_REPETITION_PENALTY", "1.1"))
VAD_THRESHOLD = float(os.getenv("VAD_THRESHOLD", "0.5"))
VAD_MIN_SPEECH_DURATION_MS = int(os.getenv("VAD_MIN_SPEECH_DURATION_MS", "250"))
VAD_MIN_SILENCE_DURATION_MS = int(os.getenv("VAD_MIN_SILENCE_DURATION_MS", "500"))
VAD_SPEECH_PAD_MS = int(os.getenv("VAD_SPEECH_PAD_MS", "200"))
LANGUAGE_CONFIDENCE_WARNING_THRESHOLD = float(os.getenv("LANGUAGE_CONFIDENCE_WARNING_THRESHOLD", "0.5"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
DOWNLOAD_CONNECT_TIMEOUT = int(os.getenv("DOWNLOAD_CONNECT_TIMEOUT", "10"))
DOWNLOAD_READ_TIMEOUT = int(os.getenv("DOWNLOAD_READ_TIMEOUT", "30"))
DOWNLOAD_TIMEOUT = (DOWNLOAD_CONNECT_TIMEOUT, DOWNLOAD_READ_TIMEOUT)
DOWNLOAD_WALL_TIMEOUT = int(os.getenv("DOWNLOAD_WALL_TIMEOUT", "90"))
MAX_DURATION_SECONDS = int(os.getenv("MAX_DURATION_SECONDS", "1800"))
MAX_CONCURRENT_TRANSCRIPTIONS = max(1, int(os.getenv("MAX_CONCURRENT_TRANSCRIPTIONS", "1")))
LOW_CONFIDENCE_AVG_LOGPROB = float(os.getenv("LOW_CONFIDENCE_AVG_LOGPROB", "-1.0"))
SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".webm", ".mp4", ".mpeg", ".mpga"}
BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}

_model = None
_model_error = None
_model_lock = threading.Lock()
_transcribe_semaphore = threading.Semaphore(MAX_CONCURRENT_TRANSCRIPTIONS)


class TranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    recording_url: str = Field(min_length=1, max_length=4096)
    language: str | None = Field(default=None, max_length=32)


class Word(BaseModel):
    word: str
    start: float | None = None
    end: float | None = None
    probability: float | None = None


class Segment(BaseModel):
    start: float
    end: float
    speaker: str = "unknown"
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    words: list[Word] = Field(default_factory=list)


class AudioMetrics(BaseModel):
    duration_seconds: float
    speech_duration_seconds: float
    non_speech_duration_seconds: float
    speech_percentage: float
    non_speech_percentage: float
    word_count: int
    words_per_minute: float
    initial_non_speech_seconds: float
    final_non_speech_seconds: float


class Interval(BaseModel):
    start: float
    end: float
    duration: float


class VADResult(BaseModel):
    model: str = "silero"
    speech_segments: list[Interval]
    non_speech_segments: list[Interval]
    longest_non_speech_seconds: float
    non_speech_count_over_3_seconds: int
    non_speech_count_over_5_seconds: int
    non_speech_count_over_10_seconds: int
    speech_segments_count: int = 0
    zero_speech_detected: bool = False
    parameters: dict[str, Any] = Field(default_factory=dict)


class TranscribeResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    call_id: str
    status: Literal["completed", "failed"]
    language: str | None
    transcript: str
    segments: list[Segment]
    vad: VADResult
    audio_metrics: AudioMetrics
    processing_time_seconds: float
    database_saved: bool
    model: str | None = None
    language_probability: float | None = None
    audio_info: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
    processing: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    model: str
    model_ready: bool
    model_error: str | None = None


class ErrorResponse(BaseModel):
    detail: str
    call_id: str | None = None
    status: str = "failed"


class HostnameVerifyingHTTPSConnection(HTTPSConnection):
    def __init__(self, *args, original_hostname: str | None = None, ip_resolver=None, **kwargs):
        self.original_hostname = original_hostname
        self.ip_resolver = ip_resolver
        super().__init__(*args, **kwargs)

    def connect(self):
        original_host = self.original_hostname or self.host
        ips = self.ip_resolver(original_host) if self.ip_resolver else [self.host]
        ips = sorted(list(dict.fromkeys(ips)), key=lambda ip: 0 if ipaddress.ip_address(ip).version == 4 else 1)
        last_err = None
        for ip in ips:
            try:
                self.host = ip
                self.server_hostname = original_host
                self.assert_hostname = original_host
                return super().connect()
            except Exception as e:
                last_err = e
                self.sock = None
        if last_err:
            raise last_err
        raise OSError(f"Could not connect to validated IPs for {original_host}")


class HostnameVerifyingHTTPConnection(HTTPConnection):
    def __init__(self, *args, original_hostname: str | None = None, ip_resolver=None, **kwargs):
        self.original_hostname = original_hostname
        self.ip_resolver = ip_resolver
        super().__init__(*args, **kwargs)

    def connect(self):
        original_host = self.original_hostname or self.host
        ips = self.ip_resolver(original_host) if self.ip_resolver else [self.host]
        ips = sorted(list(dict.fromkeys(ips)), key=lambda ip: 0 if ipaddress.ip_address(ip).version == 4 else 1)
        last_err = None
        for ip in ips:
            try:
                self.host = ip
                super().connect()
                return
            except Exception as e:
                last_err = e
                self.sock = None
        if last_err:
            raise last_err
        raise OSError(f"Could not connect to validated IPs for {original_host}")


class PinnedIPAdapter(HTTPAdapter):
    """Connect to validated public IPs while preserving TLS hostname verification."""

    def __init__(self, hostname: str, ips: list[str], **kwargs):
        self.hostname = hostname.lower()
        self.ips = ips
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        self.poolmanager = PoolManager(num_pools=connections, maxsize=maxsize, block=block, **pool_kwargs)

    def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
        conn = super().get_connection_with_tls_context(request, verify, proxies=proxies, cert=cert)
        try:
            scheme = urlsplit(request.url).scheme.lower()
        except Exception:
            scheme = "https"
        if scheme == "https":
            conn.ConnectionCls = HostnameVerifyingHTTPSConnection
        else:
            conn.ConnectionCls = HostnameVerifyingHTTPConnection
        if hasattr(conn, "conn_kw"):
            conn.conn_kw["original_hostname"] = self.hostname
            conn.conn_kw["ip_resolver"] = resolve_public_ips
        return conn




def _load_model():
    global _model, _model_error
    with _model_lock:
        if _model is not None:
            return _model
        try:
            logger.info("Loading Whisper model=%s compute=%s cpu_threads=%s", MODEL, COMPUTE_TYPE, CPU_THREADS)
            _model = WhisperModel(MODEL, device="cpu", compute_type=COMPUTE_TYPE, cpu_threads=CPU_THREADS)
            _model_error = None
            logger.info("Model loaded")
            return _model
        except Exception as e:
            _model_error = str(e)
            logger.exception("Model load failed")
            raise


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        _load_model()
    except Exception:
        pass
    yield


app = FastAPI(title="BPO STT Worker", version="0.2.0", lifespan=lifespan)


def authorize(x_api_key: str = Header(default="")):
    expected = os.getenv("STT_API_KEY", "")
    if not expected or not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(401, "Unauthorized")
    return True


NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")


def _embedded_ipv4(addr: ipaddress._IPAddressBase) -> ipaddress.IPv4Address | None:
    if isinstance(addr, ipaddress.IPv6Address) and addr in NAT64_WELL_KNOWN:
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return None


def _classify_ip(ip: str) -> tuple[bool, str]:
    """Return (allowed_for_public_fetch, reason_if_blocked)."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False, "invalid_ip"

    if str(addr) == "169.254.169.254":
        return False, "cloud_metadata_ip"
    if addr.is_loopback:
        return False, "loopback"
    if addr.is_link_local:
        return False, "link_local"
    if addr.is_multicast:
        return False, "multicast"
    if addr.is_unspecified:
        return False, "unspecified"
    if addr.is_private:
        return False, "private"

    embedded_v4 = _embedded_ipv4(addr)
    if embedded_v4 is not None:
        ok, reason = _classify_ip(str(embedded_v4))
        if not ok:
            return False, f"nat64_embedded_{reason}"
        return True, "nat64_public"

    if addr.version == 4 and addr in ipaddress.ip_network("100.64.0.0/10"):
        return False, "carrier_grade_nat"
    if addr.version == 4 and addr in ipaddress.ip_network("192.0.0.0/24"):
        return False, "ietf_protocol_assignment"
    if addr.version == 4 and addr in ipaddress.ip_network("198.18.0.0/15"):
        return False, "benchmarking"

    # is_global is the primary public-routability signal; reserved ranges that are not
    # otherwise explicitly blocked above are rejected as non-public.
    if not addr.is_global:
        if addr.is_reserved:
            return False, "reserved_non_global"
        return False, "non_global"

    # For globally-routable addresses, only block reserved ranges we know are unsafe.
    # NAT64 well-known prefix is handled above; other reserved globals should be rare.
    if addr.is_reserved:
        return False, "reserved"

    return True, "public"


def _is_blocked_ip(ip: str) -> bool:
    allowed, _ = _classify_ip(ip)
    return not allowed


def _is_metadata_ip(ip: str) -> bool:
    allowed, reason = _classify_ip(ip)
    return (not allowed) and reason == "cloud_metadata_ip"


def resolve_public_ips(hostname: str) -> list[str]:
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        raise HTTPException(400, "Invalid recording URL host")
    if host in BLOCKED_HOSTNAMES or host.endswith(".localhost") or host.endswith(".local"):
        logger.warning("URL rejected host=%s resolved_ips=[] reason=blocked_hostname", host)
        raise HTTPException(400, "Recording host is not allowed")

    # Literal IP
    try:
        ip_obj = ipaddress.ip_address(host)
        ip = str(ip_obj)
        allowed, reason = _classify_ip(ip)
        if not allowed:
            logger.warning("URL rejected host=%s resolved_ips=[%s] reason=%s", host, ip, reason)
            if reason in {"private", "loopback", "link_local", "carrier_grade_nat", "reserved_non_global", "non_global", "reserved"}:
                raise HTTPException(400, "Non-public host is not allowed")
            raise HTTPException(400, f"Recording host is not allowed: {reason}")
        logger.info("URL validated host=%s resolved_ips=[%s] reason=%s", host, ip, reason)
        return [ip]
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        logger.warning("URL rejected host=%s resolved_ips=[] reason=dns_resolution_failed", host)
        raise HTTPException(400, "Could not resolve recording host")

    resolved = []
    for info in infos:
        ip = info[4][0]
        if ip not in resolved:
            resolved.append(ip)

    if not resolved:
        logger.warning("URL rejected host=%s resolved_ips=[] reason=no_resolved_ips", host)
        raise HTTPException(400, "Could not resolve recording host")

    safe_ips = []
    rejected = []
    for ip in resolved:
        allowed, reason = _classify_ip(ip)
        if allowed:
            safe_ips.append(ip)
        else:
            rejected.append(f"{ip}:{reason}")

    if safe_ips:
        if rejected:
            logger.info(
                "URL validated host=%s resolved_ips=%s safe_ips=%s rejected=%s",
                host, resolved, safe_ips, rejected,
            )
        else:
            logger.info("URL validated host=%s resolved_ips=%s reason=public", host, resolved)
        # Prefer IPv4 for broad compatibility; keep all safe IPs.
        safe_ips.sort(key=lambda ip: 0 if ipaddress.ip_address(ip).version == 4 else 1)
        return safe_ips

    reasons = ", ".join(rejected) if rejected else "unknown"
    logger.warning("URL rejected host=%s resolved_ips=%s reason=all_ips_blocked details=%s", host, resolved, reasons)
    # If the host resolved only to private/loopback/link-local/internal ranges, give a clear message.
    blocked_reasons = {r.split(":", 1)[1] for r in rejected if ":" in r}
    if blocked_reasons and blocked_reasons.issubset({"private", "loopback", "link_local", "carrier_grade_nat", "cloud_metadata_ip", "reserved_non_global", "non_global"}):
        raise HTTPException(400, "Non-public host is not allowed")
    raise HTTPException(400, "Recording host resolved to no allowed public IP addresses")


def validate_url(url: str) -> tuple[str, list[str], int | None]:
    try:
        u = urlsplit(url)
    except Exception:
        raise HTTPException(400, "Invalid recording URL")
    scheme = (u.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise HTTPException(400, "Only public http/https recording URLs are allowed")
    hostname = (u.hostname or "").lower()
    if not hostname:
        raise HTTPException(400, "Invalid recording URL")
    if u.username or u.password:
        raise HTTPException(400, "Recording URL credentials are not allowed")
    port = u.port
    if port is not None and port not in {80, 443}:
        raise HTTPException(400, "Recording URL port is not allowed")
    ips = resolve_public_ips(hostname)
    return hostname, ips, port


def _build_safe_session(hostname: str, ips: list[str]) -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    adapter = PinnedIPAdapter(hostname, ips, max_retries=0)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def safe_download(url: str, path: str):
    start = time.monotonic()
    current = url
    for _ in range(5):
        hostname, ips, _ = validate_url(current)
        with _build_safe_session(hostname, ips) as s:
            with s.get(
                current,
                stream=True,
                timeout=DOWNLOAD_TIMEOUT,
                allow_redirects=False,
                headers={"User-Agent": "stt-worker/0.2.0"},
                verify=True,
            ) as r:
                if r.status_code in {301, 302, 303, 307, 308}:
                    loc = r.headers.get("location")
                    if not loc:
                        raise HTTPException(400, "Redirect without location")
                    current = urljoin(current, loc)
                    # Validate redirect target before following.
                    validate_url(current)
                    if time.monotonic() - start > DOWNLOAD_WALL_TIMEOUT:
                        raise HTTPException(408, "Download timeout")
                    continue
                if r.status_code != 200:
                    raise HTTPException(400, f"Download failed with status {r.status_code}")

                content_length = r.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > MAX_UPLOAD_BYTES:
                            raise HTTPException(413, "Recording too large")
                    except ValueError:
                        pass

                ctype = (r.headers.get("content-type") or "").lower()
                if "text/html" in ctype or "application/xhtml+xml" in ctype:
                    raise HTTPException(400, "Recording URL returned HTML, not audio")

                size = 0
                with open(path, "wb") as f:
                    for chunk in r.iter_content(65536):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > MAX_UPLOAD_BYTES:
                            raise HTTPException(413, "Recording too large")
                        if time.monotonic() - start > DOWNLOAD_WALL_TIMEOUT:
                            raise HTTPException(408, "Download timeout")
                        f.write(chunk)
                if size == 0:
                    raise HTTPException(400, "Downloaded file is empty")
                return
    raise HTTPException(400, "Too many redirects")
def _round(x: float | int | None, nd: int = 2) -> float:
    return round(float(x or 0.0), nd)


def merge_intervals(intervals: list[tuple[float, float]], join_gap: float = 0.0) -> list[tuple[float, float]]:
    if not intervals:
        return []
    cleaned = []
    for s, e in intervals:
        s = float(max(0.0, s))
        e = float(max(s, e))
        if e - s <= 0:
            continue
        cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort()
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + join_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def intervals_complement(speech: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    duration = max(0.0, float(duration))
    if duration == 0:
        return []
    speech = merge_intervals([(max(0.0, s), min(duration, e)) for s, e in speech])
    nonspeech = []
    cur = 0.0
    for s, e in speech:
        if s > cur:
            nonspeech.append((cur, s))
        cur = max(cur, e)
    if cur < duration:
        nonspeech.append((cur, duration))
    return [(s, e) for s, e in nonspeech if e - s > 1e-6]


def _stream_duration(container: av.container.InputContainer, stream: av.audio.stream.AudioStream) -> float | None:
    if container.duration is not None:
        return container.duration / float(av.time_base)
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    return None


def decode_audio_pcm(audio_path: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode any supported audio file to 16 kHz mono float32 PCM.

    The original channel metadata is preserved and, for stereo recordings, the
    channel energies are reported. When one stereo channel is effectively silent
    that channel is used directly so downmixing cannot cancel the useful signal.
    """
    try:
        with av.open(audio_path, mode="r", metadata_errors="ignore") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise HTTPException(400, "No audio stream found")
            stream = audio_streams[0]
            ctx = stream.codec_context
            original_channels = int(getattr(ctx, "channels", 0) or 0) or 1
            original_sample_rate = int(getattr(ctx, "sample_rate", 0) or 0)
            codec_name = getattr(ctx, "name", None)
            layout_name = getattr(getattr(ctx, "layout", None), "name", None)
            container_duration = _stream_duration(container, stream)
            use_stereo = original_channels == 2
            resampler = av.audio.resampler.AudioResampler(
                format="s16",
                layout="stereo" if use_stereo else "mono",
                rate=16000,
            )
            chunks = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    arr = out.to_ndarray()
                    chunks.append(arr.reshape(-1))
            for out in resampler.resample(None):
                arr = out.to_ndarray()
                chunks.append(arr.reshape(-1))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Audio decode/validation failed")
        raise HTTPException(400, "Invalid or unsupported audio file")

    if not chunks:
        raise HTTPException(400, "No decodable audio samples found")
    interleaved = np.concatenate(chunks).astype(np.float32) / 32768.0
    interleaved = np.nan_to_num(interleaved, nan=0.0, posinf=0.0, neginf=0.0)

    channel_energies: dict[str, float] = {}
    mono_source = "mono"
    if use_stereo:
        left = interleaved[0::2]
        right = interleaved[1::2]
        samples = min(left.size, right.size)
        if samples == 0:
            raise HTTPException(400, "No decodable audio samples found")
        left = left[:samples]
        right = right[:samples]
        left_rms = float(np.sqrt(np.mean(np.square(left))))
        right_rms = float(np.sqrt(np.mean(np.square(right))))
        channel_energies = {
            "left_rms": _round(left_rms, 6),
            "right_rms": _round(right_rms, 6),
        }
        loudest = max(left_rms, right_rms)
        quietest = min(left_rms, right_rms)
        if loudest > 0.0 and quietest < loudest * 0.1:
            if left_rms >= right_rms:
                mono = left
                mono_source = "left"
            else:
                mono = right
                mono_source = "right"
        else:
            mono = (left + right) / 2.0
            mono_source = "mixed"
    else:
        mono = interleaved

    if mono.size == 0:
        raise HTTPException(400, "No decodable audio samples found")
    duration = float(mono.size) / 16000.0
    info = {
        "duration_seconds": _round(duration, 3),
        "decoded_sample_rate": 16000,
        "decoded_channels": 1,
        "original_channels": original_channels,
        "original_sample_rate": original_sample_rate,
        "codec": codec_name,
        "channel_layout": layout_name,
        "channel_energies": channel_energies,
        "mono_source": mono_source,
        "container_duration_seconds": _round(container_duration, 3) if container_duration else None,
    }
    return mono.astype(np.float32, copy=False), info


def _ensure_pcm(audio: str | np.ndarray) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        arr = audio
    else:
        arr, _ = decode_audio_pcm(str(audio))
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.int16:
        arr = arr.astype(np.float64) / float(np.iinfo(arr.dtype).max)
    elif arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def get_vad_options() -> VadOptions:
    return VadOptions(
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=VAD_MIN_SPEECH_DURATION_MS,
        min_silence_duration_ms=VAD_MIN_SILENCE_DURATION_MS,
        speech_pad_ms=VAD_SPEECH_PAD_MS,
    )


def extract_vad_intervals(audio: str | np.ndarray, duration: float) -> list[tuple[float, float]]:
    pcm = _ensure_pcm(audio)
    if pcm.size == 0 or duration <= 0:
        return []
    try:
        ts = get_speech_timestamps(pcm, vad_options=get_vad_options(), sampling_rate=16000)
    except Exception:
        logger.exception("VAD extraction failed")
        return []
    intervals = []
    for item in ts:
        start = float(item.get("start", 0)) / 16000.0
        end = float(item.get("end", 0)) / 16000.0
        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if end > start:
            intervals.append((start, end))
    return merge_intervals(intervals)


def analyze_audio(audio: str | np.ndarray, duration: float, segments: list[dict[str, Any]]):
    duration = max(0.0, float(duration))
    speech = extract_vad_intervals(audio, duration)
    speech = merge_intervals([(max(0.0, s), min(duration, e)) for s, e in speech])
    non_speech = intervals_complement(speech, duration)

    speech_dur = sum(e - s for s, e in speech)
    non_speech_dur = max(0.0, duration - speech_dur)
    word_count = 0
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if text:
            word_count += len(text.split())
    wpm = (word_count / (speech_dur / 60.0)) if speech_dur > 0 else 0.0

    longest_non = max((e - s for s, e in non_speech), default=0.0)
    over3 = sum(1 for s, e in non_speech if (e - s) > 3.0)
    over5 = sum(1 for s, e in non_speech if (e - s) > 5.0)
    over10 = sum(1 for s, e in non_speech if (e - s) > 10.0)
    initial_non = 0.0
    final_non = 0.0
    if non_speech:
        if non_speech[0][0] <= 1e-6:
            initial_non = non_speech[0][1] - non_speech[0][0]
        if abs(non_speech[-1][1] - duration) <= 1e-3:
            final_non = non_speech[-1][1] - non_speech[-1][0]

    audio_metrics = {
        "duration_seconds": _round(duration),
        "speech_duration_seconds": _round(speech_dur),
        "non_speech_duration_seconds": _round(non_speech_dur),
        "speech_percentage": _round((speech_dur / duration * 100.0) if duration > 0 else 0.0),
        "non_speech_percentage": _round((non_speech_dur / duration * 100.0) if duration > 0 else 0.0),
        "word_count": int(word_count),
        "words_per_minute": _round(wpm),
        "initial_non_speech_seconds": _round(initial_non),
        "final_non_speech_seconds": _round(final_non),
    }
    vad = {
        "model": "silero",
        "speech_segments": [{"start": _round(s), "end": _round(e), "duration": _round(e - s)} for s, e in speech],
        "non_speech_segments": [{"start": _round(s), "end": _round(e), "duration": _round(e - s)} for s, e in non_speech],
        "longest_non_speech_seconds": _round(longest_non),
        "non_speech_count_over_3_seconds": over3,
        "non_speech_count_over_5_seconds": over5,
        "non_speech_count_over_10_seconds": over10,
        "speech_segments_count": len(speech),
        "zero_speech_detected": speech_dur <= 0.0,
        "parameters": {
            "threshold": VAD_THRESHOLD,
            "min_speech_duration_ms": VAD_MIN_SPEECH_DURATION_MS,
            "min_silence_duration_ms": VAD_MIN_SILENCE_DURATION_MS,
            "speech_pad_ms": VAD_SPEECH_PAD_MS,
            "sampling_rate": 16000,
        },
    }
    return audio_metrics, vad


# Database storage is intentionally disabled in stateless mode.


def decode_audio_info(audio_path: str) -> tuple[float, int]:
    _pcm, info = decode_audio_pcm(audio_path)
    return float(info["duration_seconds"]), int(info["original_channels"])


KNOWN_WHISPER_LANGUAGES = {
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da", "de", "el",
    "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy",
    "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi",
    "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru",
    "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl",
    "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh",
}


def normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    lang = language.strip().lower()
    if not lang:
        return None
    # Normalize common labels; Faster Whisper auto-detect handles Hinglish/mixed speech.
    aliases = {
        "auto": None,
        "detect": None,
        "automatic": None,
        "english": "en",
        "hindi": "hi",
        "hinglish": None,
        "hi-en": None,
        "en-hi": None,
        "mixed": None,
    }
    normalized = aliases.get(lang, lang)
    if normalized is None:
        return None
    if normalized not in KNOWN_WHISPER_LANGUAGES:
        base = re.split(r"[-_]", normalized)[0]
        if base in KNOWN_WHISPER_LANGUAGES:
            normalized = base
    if normalized not in KNOWN_WHISPER_LANGUAGES:
        logger.warning("Unknown language '%s' requested; falling back to auto-detect", lang)
        return None
    return normalized


def transcribe_audio(audio: str | np.ndarray, language: str | None):
    model = _load_model()
    pcm = _ensure_pcm(audio)
    segments, info = model.transcribe(
        pcm,
        language=normalize_language(language),
        task=WHISPER_TASK,
        beam_size=BEAM_SIZE,
        temperature=WHISPER_TEMPERATURE,
        condition_on_previous_text=WHISPER_CONDITION_ON_PREVIOUS_TEXT,
        vad_filter=WHISPER_VAD_FILTER,
        vad_parameters=get_vad_options(),
        word_timestamps=WHISPER_WORD_TIMESTAMPS,
        no_speech_threshold=NO_SPEECH_THRESHOLD,
        compression_ratio_threshold=COMPRESSION_RATIO_THRESHOLD,
        log_prob_threshold=LOG_PROB_THRESHOLD,
        repetition_penalty=REPETITION_PENALTY,
    )
    rows = []
    for s in segments:
        text = (s.text or "").strip()
        avg_logprob = float(s.avg_logprob) if s.avg_logprob is not None else None
        no_speech_prob = float(s.no_speech_prob) if getattr(s, "no_speech_prob", None) is not None else None
        compression_ratio = float(s.compression_ratio) if getattr(s, "compression_ratio", None) is not None else None
        rows.append(
            {
                "start": _round(s.start, 3),
                "end": _round(s.end, 3),
                "speaker": "unknown",
                "text": text,
                "avg_logprob": None if avg_logprob is None else _round(avg_logprob, 4),
                "no_speech_prob": None if no_speech_prob is None else _round(no_speech_prob, 4),
                "compression_ratio": None if compression_ratio is None else _round(compression_ratio, 4),
                "needs_review": False,
                "review_reasons": [],
                "words": [
                    {
                        "word": w.word,
                        "start": None if w.start is None else _round(w.start, 3),
                        "end": None if w.end is None else _round(w.end, 3),
                        "probability": None if w.probability is None else _round(w.probability, 4),
                    }
                    for w in (s.words or [])
                ],
            }
        )
    return rows, info


def _word_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE) if t]


def is_repetitive_text(text: str) -> bool:
    tokens = _word_tokens(text)
    if len(tokens) < 3:
        return False
    for size in range(1, 5):
        if len(tokens) < size * 2:
            continue
        grams = [tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]
        gram, count = Counter(grams).most_common(1)[0]
        if count >= 3 and (count * size) / len(tokens) >= 0.5:
            return True
    unique_ratio = len(set(tokens)) / len(tokens)
    return len(tokens) >= 6 and unique_ratio < 0.35


def invalid_unicode_reasons(text: str) -> list[str]:
    reasons = []
    if not text:
        return reasons
    if "\ufffd" in text:
        reasons.append("replacement_character")
    for ch in text:
        if ch in "\t\n\r":
            continue
        code = ord(ch)
        if 0xFDD0 <= code <= 0xFDEF or (code & 0xFFFF) in {0xFFFE, 0xFFFF}:
            reasons.append("noncharacter")
            break
        category = unicodedata.category(ch)
        if category == "Cs":
            reasons.append("lone_surrogate")
            break
        if category == "Co":
            reasons.append("private_use_character")
            break
        if category == "Cc":
            reasons.append("control_character")
            break
        if category == "Cn":
            reasons.append("unassigned_code_point")
            break
    return reasons


def suspicious_timestamp_reasons(segment: dict[str, Any], duration: float) -> list[str]:
    reasons = []
    start = segment.get("start")
    end = segment.get("end")
    if start is None or end is None:
        reasons.append("missing_segment_timestamp")
    else:
        start = float(start)
        end = float(end)
        if not math.isfinite(start) or not math.isfinite(end):
            reasons.append("non_finite_segment_timestamp")
        elif start < 0.0 or end < 0.0:
            reasons.append("negative_segment_timestamp")
        elif end <= start:
            reasons.append("non_positive_segment_duration")
        else:
            if start > duration + 0.5 or end > duration + 0.5:
                reasons.append("segment_timestamp_beyond_audio")
            if end - start < 0.02:
                reasons.append("implausibly_short_segment")
            if end - start > max(duration, 0.0) + 0.5:
                reasons.append("implausible_segment_duration")
    words = segment.get("words") or []
    for word in words:
        w_start = word.get("start")
        w_end = word.get("end")
        if w_start is None or w_end is None:
            continue
        w_start = float(w_start)
        w_end = float(w_end)
        if not math.isfinite(w_start) or not math.isfinite(w_end):
            reasons.append("non_finite_word_timestamp")
            break
        if w_start < 0.0 or w_end < 0.0 or w_end < w_start:
            reasons.append("invalid_word_timestamp")
            break
        if w_end > duration + 0.5:
            reasons.append("word_timestamp_beyond_audio")
            break
        if start is not None and end is not None:
            if w_start < float(start) - 0.5 or w_end > float(end) + 0.5:
                reasons.append("word_timestamp_outside_segment")
                break
    return reasons


def segment_review_reasons(segment: dict[str, Any], duration: float) -> list[str]:
    reasons = []
    text = (segment.get("text") or "").strip()
    if not text:
        reasons.append("empty_text")
    avg_logprob = segment.get("avg_logprob")
    if avg_logprob is not None and float(avg_logprob) < LOW_CONFIDENCE_AVG_LOGPROB:
        reasons.append("low_confidence")
    no_speech_prob = segment.get("no_speech_prob")
    if no_speech_prob is not None and float(no_speech_prob) > NO_SPEECH_THRESHOLD:
        reasons.append("possible_non_speech")
    compression_ratio = segment.get("compression_ratio")
    if compression_ratio is not None and float(compression_ratio) > COMPRESSION_RATIO_THRESHOLD:
        reasons.append("high_compression_ratio")
    if is_repetitive_text(text):
        reasons.append("repetitive_hallucination")
    reasons.extend(invalid_unicode_reasons(text))
    reasons.extend(suspicious_timestamp_reasons(segment, duration))
    return list(dict.fromkeys(reasons))


def apply_quality_flags(segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    previous_end = None
    for segment in segments:
        reasons = segment_review_reasons(segment, duration)
        start = segment.get("start")
        end = segment.get("end")
        if previous_end is not None and start is not None and float(start) < float(previous_end) - 0.5:
            reasons.append("overlapping_segment_timestamp")
        reasons = list(dict.fromkeys(reasons))
        segment["review_reasons"] = reasons
        segment["needs_review"] = bool(reasons)
        if end is not None:
            previous_end = float(end)
    return segments


def build_quality(
    segments: list[dict[str, Any]],
    audio_metrics: dict[str, Any],
    vad: dict[str, Any],
    info: Any,
) -> dict[str, Any]:
    warnings = []
    word_count = int(audio_metrics.get("word_count", 0))
    zero_speech = bool(vad.get("zero_speech_detected", False))
    speech_seconds = float(audio_metrics.get("speech_duration_seconds", 0.0))
    inconsistent = zero_speech and word_count > 0
    if inconsistent:
        warnings.append("vad_zero_speech_but_transcript_present")
        for segment in segments:
            reasons = list(segment.get("review_reasons") or [])
            if "vad_transcript_inconsistency" not in reasons:
                reasons.append("vad_transcript_inconsistency")
            segment["review_reasons"] = reasons
            segment["needs_review"] = True
    if not zero_speech and speech_seconds > 0 and word_count == 0:
        warnings.append("speech_detected_but_no_transcript")
    if word_count == 0:
        warnings.append("empty_transcript")
    language_probability = getattr(info, "language_probability", None)
    if (
        language_probability is not None
        and float(language_probability) < LANGUAGE_CONFIDENCE_WARNING_THRESHOLD
    ):
        warnings.append("low_language_detection_confidence")
    flagged = sum(1 for segment in segments if segment.get("needs_review"))
    if flagged:
        warnings.append("segments_flagged_for_review")
    warnings = list(dict.fromkeys(warnings))
    needs_review = bool(inconsistent or flagged or word_count == 0)
    if inconsistent:
        result_status = "inconsistent"
    elif needs_review:
        result_status = "needs_review"
    else:
        result_status = "ok"
    return {
        "result_status": result_status,
        "needs_review": needs_review,
        "inconsistent": inconsistent,
        "warnings": warnings,
        "segment_count": len(segments),
        "flagged_segments": flagged,
        "word_count": word_count,
        "language_probability": None
        if language_probability is None
        else _round(float(language_probability), 4),
    }



@app.get("/", response_model=HealthResponse)
def root_health():
    return {
        "status": "running",
        "model": MODEL,
        "model_ready": _model is not None,
        "model_error": _model_error,
    }


@app.get("/health", response_model=HealthResponse)
def healthcheck():
    return root_health()


@app.post(
    "/transcribe",
    response_model=TranscribeResponse,
    responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def transcribe(req: TranscribeRequest, _: bool = Depends(authorize)):
    call_id = str(uuid.uuid4())
    started = time.monotonic()

    if not _transcribe_semaphore.acquire(blocking=False):
        raise HTTPException(429, "Worker busy, try again shortly")

    try:
        try:
            _load_model()
        except Exception:
            raise HTTPException(503, "Model is not ready")

        with tempfile.TemporaryDirectory() as tmp:
            ext = ".audio"
            audio_path = os.path.join(tmp, f"recording{ext}")
            safe_download(req.recording_url, audio_path)

            decode_started = time.monotonic()
            pcm, audio_info = decode_audio_pcm(audio_path)
            decode_seconds = time.monotonic() - decode_started
            duration = float(pcm.size) / 16000.0
            if duration <= 0:
                raise HTTPException(400, "Could not determine audio duration")
            if duration > MAX_DURATION_SECONDS:
                raise HTTPException(400, f"Audio exceeds {MAX_DURATION_SECONDS} seconds")

            transcribe_started = time.monotonic()
            try:
                segments, info = transcribe_audio(pcm, req.language)
            except HTTPException:
                raise
            except Exception:
                logger.exception("Transcription failed")
                raise HTTPException(500, "Transcription failed")
            transcribe_seconds = time.monotonic() - transcribe_started

            segments = apply_quality_flags(segments, duration)
            transcript = " ".join(s["text"] for s in segments if s.get("text")).strip()

            vad_started = time.monotonic()
            audio_metrics, vad = analyze_audio(pcm, duration, segments)
            vad_seconds = time.monotonic() - vad_started

            quality = build_quality(segments, audio_metrics, vad, info)
            detected_language = getattr(info, "language", None)
            if not detected_language and req.language:
                detected_language = normalize_language(req.language)
            language_probability = getattr(info, "language_probability", None)

            processing = {
                "device": "cpu",
                "compute_type": COMPUTE_TYPE,
                "model": MODEL,
                "task": WHISPER_TASK,
                "beam_size": BEAM_SIZE,
                "temperature": WHISPER_TEMPERATURE,
                "condition_on_previous_text": WHISPER_CONDITION_ON_PREVIOUS_TEXT,
                "vad_filter": WHISPER_VAD_FILTER,
                "word_timestamps": WHISPER_WORD_TIMESTAMPS,
                "no_speech_threshold": NO_SPEECH_THRESHOLD,
                "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
                "log_prob_threshold": LOG_PROB_THRESHOLD,
                "repetition_penalty": REPETITION_PENALTY,
                "decode_seconds": _round(decode_seconds, 3),
                "transcription_seconds": _round(transcribe_seconds, 3),
                "vad_seconds": _round(vad_seconds, 3),
                "decoded_audio_seconds": _round(duration, 3),
            }

            response = {
                "call_id": call_id,
                "status": "completed",
                "language": detected_language,
                "language_probability": None
                if language_probability is None
                else _round(float(language_probability), 4),
                "transcript": transcript,
                "segments": segments,
                "vad": vad,
                "audio_metrics": audio_metrics,
                "quality": quality,
                "audio_info": audio_info,
                "processing": processing,
                "model": MODEL,
                "processing_time_seconds": _round(time.monotonic() - started, 3),
                "database_saved": False,
            }
            return response

    except HTTPException as e:
        logger.warning("Request failed status=%s call_id=%s detail=%s", e.status_code, call_id, e.detail)
        raise
    except Exception as e:
        logger.exception("Unhandled transcription error call_id=%s", call_id)
        raise HTTPException(500, f"Transcription failed: {type(e).__name__}: {e}")
    finally:
        _transcribe_semaphore.release()


@app.get(
    "/transcriptions/{call_id}",
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def get_transcript(call_id: str, _: bool = Depends(authorize)):
    raise HTTPException(503, "Transcription storage is unavailable in stateless mode")


