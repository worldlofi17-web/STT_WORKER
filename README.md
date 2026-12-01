# BPO STT Worker

Standalone FastAPI speech-to-text microservice. It accepts a public recording URL, downloads audio, validates content, transcribes with Faster Whisper, performs actual Silero VAD analysis, calculates audio metrics, stores the result in MySQL, and returns structured JSON.

## What it does

`Recording URL -> Download -> Decode/Validate -> Transcription -> Actual VAD -> Audio Metrics -> MySQL -> Structured JSON`

## Stack

- Python 3.11
- FastAPI + Uvicorn
- Faster Whisper (`large-v3-turbo` default, CPU `int8`)
- Silero VAD via `faster_whisper.vad.get_speech_timestamps`
- PyAV + NumPy for audio decode/VAD prep
- MySQL (local, `mysql-connector-python` connection pool)
- Streamlit test dashboard (`app.py`) calling FastAPI

## Setup

1. **MySQL**
   - Start a local MySQL server on `127.0.0.1:3306` (default user `root`).
   - The app auto-creates the `stt_worker` database and `transcriptions` table on startup.
   - Manual option: run `schema.sql` (fresh) or `migration.sql` (non-destructive ensure).
2. **Environment**
   - Copy `.env.example` to `.env` and fill secrets. Do not commit `.env`.
   - Required: `STT_API_KEY`, `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`.
3. **Install & run**
   ```bash
   pip install -r requirements.txt
   uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
4. **Streamlit tester** (separate process; calls API only)
   ```bash
   streamlit run app.py
   ```

## API

Authentication: `x-api-key: <STT_API_KEY>` on `/transcribe` and `/transcriptions/{call_id}`.

### `POST /transcribe`
Request:
```json
{
  "recording_url": "https://any-public-domain.com/recording.mp3"
}
```
Optional fields: `language` (omit for automatic detection).

Behavior:
- Generates UUID `call_id` automatically.
- Accepts public `http`/`https` URLs from any publicly accessible domain, including signed URLs/query params and URLs without audio extensions.
- Validates URL scheme and blocks localhost/loopback/private/link-local/reserved/multicast/unspecified and cloud metadata targets.
- Resolves and validates IPv4/IPv6 addresses, pins requests to validated public IPs, and revalidates redirect destinations.
- Downloads to temp file with size/wall/timeout limits; no permanent audio storage.
- Validates actual audio by decoding with PyAV; does not trust file extension alone.
- Transcribes with Faster Whisper (`large-v3-turbo` default, CPU int8), `beam_size=5`, `word_timestamps=True`, `vad_filter=True`, `temperature=0`, `task=transcribe`.
- Performs actual Silero VAD speech interval extraction, merges overlaps, computes non-speech complement on original timeline.
- Saves complete result to MySQL; `database_saved=true` only after successful write.

Response includes: `call_id`, `status`, `language`, `transcript`, `segments`, `vad`, `audio_metrics`, `processing_time_seconds`, `database_saved`.

### `GET /health`
Returns model/config readiness. Does not require API key.

### `GET /transcriptions/{call_id}`
Returns stored API response for a call. Requires `x-api-key`.

## VAD & metrics

- Actual speech intervals from Silero VAD (`get_speech_timestamps`), merged on overlap.
- Non-speech = complement of speech within original audio duration.
- Reports speech/non-speech durations, percentages, longest non-speech, counts over 3/5/10s, initial/final non-speech, word count, WPM during detected speech.
- Does **not** claim non-speech is confirmed hold or acoustic silence.

## Security / reliability

- `x-api-key` required for transcribe/fetch endpoints.
- No domain allowlist; SSRF mitigations include scheme checks, credential/port restrictions, DNS/IP validation, blocked private/reserved/metadata ranges, redirect validation, and pinned public-IP requests.
- Signed URLs/query params are supported for download but query/fragment are stripped before storage.
- Model loaded once and reused. Configurable concurrency (`MAX_CONCURRENT_TRANSCRIPTIONS`, default 1).
- Temp files cleaned automatically via `TemporaryDirectory`.

## Tests / validation commands

```bash
# syntax
python -m py_compile main.py app.py

# local run
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

# health
curl http://localhost:8000/health

# transcribe (URL only)
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -H "x-api-key: $STT_API_KEY" \
  -d '{"recording_url":"https://any-public-domain.com/recording.mp3"}'

# unit tests
python -m pytest -q
```

## Limitations

- VAD non-speech is not confirmed hold/acoustic silence.
- Speaker separation is not enabled; segment speaker is `unknown`.
- CPU inference can be slow; Hugging Face free CPU may timeout on long audio.
- DNS/IP checks reduce SSRF risk but are not complete protection; enforce egress controls in production.
