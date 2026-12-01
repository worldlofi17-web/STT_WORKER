import ipaddress
import json
import logging
import os
import secrets
import socket
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import av
import numpy as np
import mysql.connector
import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from mysql.connector import pooling
from pydantic import BaseModel, ConfigDict, Field
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.poolmanager import PoolManager

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("stt-worker")

MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
ALLOWED_MODELS = {"large-v3", "large-v3-turbo", "medium", "small"}
if MODEL not in ALLOWED_MODELS:
    logger.warning("WHISPER_MODEL=%s not in allowed set %s; using as-is", MODEL, sorted(ALLOWED_MODELS))
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
DOWNLOAD_CONNECT_TIMEOUT = int(os.getenv("DOWNLOAD_CONNECT_TIMEOUT", "10"))
DOWNLOAD_READ_TIMEOUT = int(os.getenv("DOWNLOAD_READ_TIMEOUT", "30"))
DOWNLOAD_TIMEOUT = (DOWNLOAD_CONNECT_TIMEOUT, DOWNLOAD_READ_TIMEOUT)
DOWNLOAD_WALL_TIMEOUT = int(os.getenv("DOWNLOAD_WALL_TIMEOUT", "90"))
MAX_DURATION_SECONDS = int(os.getenv("MAX_DURATION_SECONDS", "1800"))
MAX_CONCURRENT_TRANSCRIPTIONS = max(1, int(os.getenv("MAX_CONCURRENT_TRANSCRIPTIONS", "1")))
LOW_CONFIDENCE_AVG_LOGPROB = float(os.getenv("LOW_CONFIDENCE_AVG_LOGPROB", "-1.0"))
DB_MAX_RETRIES = int(os.getenv("DB_MAX_RETRIES", "2"))
MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "Solu@8957")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "stt_worker")
SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".webm", ".mp4", ".mpeg", ".mpga"}
BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}

_model = None
_model_error = None
_model_lock = threading.Lock()
_transcribe_semaphore = threading.Semaphore(MAX_CONCURRENT_TRANSCRIPTIONS)
_db_pool = None
_db_pool_lock = threading.Lock()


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
    needs_review: bool = False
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
    speech_segments: list[Interval]
    non_speech_segments: list[Interval]
    longest_non_speech_seconds: float
    non_speech_count_over_3_seconds: int
    non_speech_count_over_5_seconds: int
    non_speech_count_over_10_seconds: int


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
        init_db()
        logger.info("MySQL ready database=%s", MYSQL_DATABASE)
    except Exception:
        logger.exception("MySQL initialization failed")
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


def extract_vad_intervals(audio_path: str, duration: float) -> list[tuple[float, float]]:
    with av.open(audio_path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return []
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                arr = out.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                chunks.append(arr.astype(np.int16).reshape(-1))
    if not chunks:
        return []
    audio = np.concatenate(chunks)
    if audio.size == 0:
        return []
    vad_params = VadOptions(min_speech_duration_ms=250, min_silence_duration_ms=300)
    try:
        ts = get_speech_timestamps(audio, vad_parameters=vad_params, sampling_rate=16000)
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


def analyze_audio(audio_path: str, duration: float, segments: list[dict[str, Any]]):
    speech = extract_vad_intervals(audio_path, duration)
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
        "speech_segments": [{"start": _round(s), "end": _round(e), "duration": _round(e - s)} for s, e in speech],
        "non_speech_segments": [{"start": _round(s), "end": _round(e), "duration": _round(e - s)} for s, e in non_speech],
        "longest_non_speech_seconds": _round(longest_non),
        "non_speech_count_over_3_seconds": over3,
        "non_speech_count_over_5_seconds": over5,
        "non_speech_count_over_10_seconds": over10,
    }
    return audio_metrics, vad


_DB_COLUMNS = [
    "call_id",
    "external_call_id",
    "recording_url",
    "recording_reference",
    "transcript",
    "segments",
    "vad",
    "audio_metrics",
    "quality",
    "api_response",
    "language",
    "language_probability",
    "model_name",
    "processing_time_seconds",
    "processing_status",
    "error_details",
    "needs_review",
    "duration_seconds",
]
_JSON_COLUMNS = ("segments", "vad", "audio_metrics", "quality", "api_response")

_CREATE_DATABASE_SQL = (
    "CREATE DATABASE IF NOT EXISTS `{db}` "
    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS transcriptions (
    call_id VARCHAR(255) NOT NULL PRIMARY KEY,
    external_call_id VARCHAR(255) NULL,
    recording_url TEXT NOT NULL,
    recording_reference TEXT NULL,
    transcript LONGTEXT NOT NULL,
    segments JSON NOT NULL,
    vad JSON NOT NULL,
    audio_metrics JSON NOT NULL,
    quality JSON NOT NULL,
    api_response JSON NOT NULL,
    language VARCHAR(32) NULL,
    language_probability DOUBLE NULL,
    model_name VARCHAR(128) NULL,
    processing_time_seconds DOUBLE NULL,
    processing_status VARCHAR(32) NOT NULL DEFAULT 'completed',
    error_details TEXT NULL,
    needs_review BOOLEAN NOT NULL DEFAULT TRUE,
    duration_seconds DOUBLE NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX transcriptions_external_call_id_idx (external_call_id),
    INDEX transcriptions_created_at_idx (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
"""

_UPSERT_SQL = (
    "INSERT INTO transcriptions ({cols}) VALUES ({placeholders}) "
    "ON DUPLICATE KEY UPDATE {updates}, updated_at=CURRENT_TIMESTAMP"
).format(
    cols=", ".join(f"`{c}`" for c in _DB_COLUMNS),
    placeholders=", ".join(["%s"] * len(_DB_COLUMNS)),
    updates=", ".join(f"`{c}`=VALUES(`{c}`)" for c in _DB_COLUMNS if c != "call_id"),
)


def _connect(database: str | None = None):
    kwargs = {
        "host": MYSQL_HOST,
        "port": MYSQL_PORT,
        "user": MYSQL_USER,
        "password": MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "use_unicode": True,
        "connection_timeout": 10,
    }
    if database:
        kwargs["database"] = database
    return mysql.connector.connect(**kwargs)


def init_db():
    if not MYSQL_DATABASE.replace("_", "").isalnum():
        raise RuntimeError(f"Invalid MYSQL_DATABASE name: {MYSQL_DATABASE!r}")
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(_CREATE_DATABASE_SQL.format(db=MYSQL_DATABASE))
        conn.commit()
        cur.close()
    finally:
        conn.close()
    conn = _connect(MYSQL_DATABASE)
    try:
        cur = conn.cursor()
        cur.execute(_CREATE_TABLE_SQL)
        conn.commit()
        cur.close()
    finally:
        conn.close()


def _get_db_pool() -> pooling.MySQLConnectionPool:
    global _db_pool
    if _db_pool is not None:
        return _db_pool
    with _db_pool_lock:
        if _db_pool is None:
            _db_pool = pooling.MySQLConnectionPool(
                pool_name="stt_worker_pool",
                pool_size=max(1, int(os.getenv("MYSQL_POOL_SIZE", "5"))),
                pool_reset_session=True,
                host=MYSQL_HOST,
                port=MYSQL_PORT,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=MYSQL_DATABASE,
                charset="utf8mb4",
                use_unicode=True,
            )
    return _db_pool


def get_db():
    last_err = None
    for attempt in range(DB_MAX_RETRIES + 1):
        try:
            return _get_db_pool().get_connection()
        except Exception as e:
            last_err = e
            if attempt < DB_MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
    logger.exception("Database connection failed: %s", last_err)
    raise HTTPException(500, f"Database connection failed: {type(last_err).__name__}")


def _payload_values(payload: dict[str, Any]) -> list[Any]:
    try:
        row: dict[str, Any] = {
            "call_id": payload.get("call_id"),
            "external_call_id": payload.get("external_call_id"),
            "recording_url": payload.get("recording_url") or "",
            "recording_reference": payload.get("recording_reference"),
            "transcript": payload.get("transcript") or "",
            "segments": json.dumps(payload.get("segments") or [], ensure_ascii=False),
            "vad": json.dumps(payload.get("vad") or {}, ensure_ascii=False),
            "audio_metrics": json.dumps(payload.get("audio_metrics") or {}, ensure_ascii=False),
            "quality": json.dumps(payload.get("quality") or {}, ensure_ascii=False),
            "api_response": json.dumps(payload.get("api_response") or {}, ensure_ascii=False),
            "language": payload.get("language"),
            "language_probability": payload.get("language_probability"),
            "model_name": payload.get("model_name"),
            "processing_time_seconds": payload.get("processing_time_seconds"),
            "processing_status": payload.get("processing_status") or "completed",
            "error_details": payload.get("error_details"),
            "needs_review": 1 if payload.get("needs_review", True) else 0,
            "duration_seconds": payload.get("duration_seconds"),
        }
    except (TypeError, ValueError) as e:
        raise HTTPException(500, f"Database payload serialization failed: {e}")
    return [row.get(c) for c in _DB_COLUMNS]


def db_upsert(payload: dict[str, Any]):
    values = _payload_values(payload)
    last_err = None
    for attempt in range(DB_MAX_RETRIES + 1):
        conn = None
        cursor = None
        try:
            conn = get_db()
            cursor = conn.cursor()
            cursor.execute(_UPSERT_SQL, values)
            conn.commit()
            return True
        except Exception as e:
            last_err = e
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            if attempt < DB_MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
        finally:
            if cursor is not None:
                try:
                    cursor.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    logger.exception("Database upsert failed: %s", last_err)
    raise HTTPException(500, f"Database storage failed: {type(last_err).__name__}")


def db_fetch(call_id: str):
    conn = None
    cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM transcriptions WHERE call_id = %s LIMIT 1", (call_id,))
        row = cursor.fetchone()
    except HTTPException:
        raise
    except Exception:
        logger.exception("Database fetch failed")
        raise HTTPException(500, "Database fetch failed")
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    if not row:
        return None
    for col in _JSON_COLUMNS:
        val = row.get(col)
        if isinstance(val, (str, bytes)):
            try:
                row[col] = json.loads(val)
            except Exception:
                pass
    return row


def decode_audio_info(audio_path: str) -> tuple[float, int]:
    try:
        with av.open(audio_path) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise HTTPException(400, "No audio stream found")
            stream = audio_streams[0]
            channels = int(getattr(stream.codec_context, "channels", 0) or getattr(stream, "channels", 0) or 1)
            duration = None
            if container.duration is not None:
                duration = container.duration / float(av.time_base)
            elif stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            if duration is None or duration <= 0:
                total = 0
                rate = int(getattr(stream.codec_context, "sample_rate", 0) or 0)
                for frame in container.decode(stream):
                    if rate <= 0:
                        rate = int(getattr(frame, "sample_rate", 0) or 0)
                    total += int(getattr(frame, "samples", 0) or 0)
                if rate > 0 and total > 0:
                    duration = total / float(rate)
            if duration is None or duration <= 0:
                raise HTTPException(400, "Could not determine audio duration")
            return float(duration), max(1, channels)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Audio decode/validation failed")
        raise HTTPException(400, "Invalid or unsupported audio file")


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
        logger.warning("Unknown language '%s' requested; falling back to auto-detect", lang)
        return None
    return normalized


def transcribe_audio(audio_path: str, language: str | None):
    model = _load_model()
    segments, info = model.transcribe(
        audio_path,
        language=normalize_language(language),
        task="transcribe",
        beam_size=BEAM_SIZE,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_speech_duration_ms=250, min_silence_duration_ms=300),
        condition_on_previous_text=False,
        temperature=0,
    )
    rows = []
    for s in segments:
        text = (s.text or "").strip()
        avg_logprob = float(s.avg_logprob) if s.avg_logprob is not None else -10.0
        rows.append(
            {
                "start": _round(s.start),
                "end": _round(s.end),
                "speaker": "unknown",
                "text": text,
                "avg_logprob": _round(avg_logprob, 4),
                "needs_review": avg_logprob < LOW_CONFIDENCE_AVG_LOGPROB,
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


def make_storage_payload(response: dict[str, Any], recording_url: str) -> dict[str, Any]:
    # Never persist query params or signed URL secrets.
    sanitized_url = urlsplit(recording_url)._replace(query="", fragment="").geturl()
    return {
        "call_id": response["call_id"],
        "recording_url": sanitized_url,
        "recording_reference": sanitized_url,
        "transcript": response.get("transcript", ""),
        "segments": response.get("segments", []),
        "vad": response.get("vad", {}),
        "audio_metrics": response.get("audio_metrics", {}),
        "quality": {
            "needs_review": any(bool(s.get("needs_review")) for s in response.get("segments", [])) or not bool(response.get("transcript", "").strip()),
            "low_confidence_segments": sum(1 for s in response.get("segments", []) if s.get("needs_review")),
            "speaker_identification_available": False,
        },
        "api_response": response,
        "language": response.get("language"),
        "language_probability": getattr(response.get("_info", None), "language_probability", None) if isinstance(response.get("_info"), object) else None,
        "model_name": MODEL,
        "processing_time_seconds": response.get("processing_time_seconds"),
        "processing_status": response.get("status", "completed"),
        "error_details": response.get("error"),
        "needs_review": any(bool(s.get("needs_review")) for s in response.get("segments", [])) or not bool(response.get("transcript", "").strip()),
        "duration_seconds": response.get("audio_metrics", {}).get("duration_seconds"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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
            duration, _channels = decode_audio_info(audio_path)
            if duration > MAX_DURATION_SECONDS:
                raise HTTPException(400, f"Audio exceeds {MAX_DURATION_SECONDS} seconds")

            try:
                segments, info = transcribe_audio(audio_path, req.language)
            except HTTPException:
                raise
            except Exception:
                logger.exception("Transcription failed")
                raise HTTPException(500, "Transcription failed")

            transcript = " ".join(s["text"] for s in segments if s.get("text")).strip()
            audio_metrics, vad = analyze_audio(audio_path, duration, segments)
            detected_language = getattr(info, "language", None)
            if not detected_language and req.language:
                detected_language = normalize_language(req.language)

            response = {
                "call_id": call_id,
                "status": "completed",
                "language": detected_language,
                "transcript": transcript,
                "segments": segments,
                "vad": vad,
                "audio_metrics": audio_metrics,
                "processing_time_seconds": _round(time.monotonic() - started, 3),
                "database_saved": False,
            }

            payload = make_storage_payload(response, req.recording_url)
            payload["language_probability"] = _round(getattr(info, "language_probability", None), 4) if getattr(info, "language_probability", None) is not None else None
            db_upsert(payload)
            response["database_saved"] = True
            payload["api_response"] = response
            payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                db_upsert(payload)
            except Exception:
                logger.exception("Failed to update api_response database_saved flag")
            return response

    except HTTPException as e:
        logger.warning("Request failed status=%s call_id=%s detail=%s", e.status_code, call_id, e.detail)
        raise
    except Exception as e:
        logger.exception("Unhandled transcription error call_id=%s", call_id)
        raise HTTPException(500, f"Transcription failed: {type(e).__name__}: {e}")
    finally:
        _transcribe_semaphore.release()


@app.get("/transcriptions/{call_id}", responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}})
def get_transcript(call_id: str, _: bool = Depends(authorize)):
    row = db_fetch(call_id)
    if not row:
        raise HTTPException(404, "Not found")
    if isinstance(row.get("api_response"), dict):
        return row["api_response"]
    return row


