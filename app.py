import json
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="BPO STT Worker", layout="wide")
st.title("BPO STT Worker - Test Dashboard")
st.caption("Calls the FastAPI /transcribe endpoint. No local Whisper model is loaded by this UI.")

with st.sidebar:
    endpoint = st.text_input("API base URL", os.getenv("STT_ENDPOINT", "http://localhost:8000"))
    api_key = st.text_input("x-api-key", type="password", value=os.getenv("STT_API_KEY", ""))
    st.markdown("**Endpoints**: `/transcribe`, `/health`, `/transcriptions/{call_id}`")

recording_url = st.text_input("Recording URL", placeholder="https://any-public-domain.com/recording.mp3")
language = st.selectbox("Language (optional, auto-detected if blank)", ["Auto", "hi", "en"])

headers = {"x-api-key": api_key}
base = endpoint.rstrip("/")

if st.button("Generate transcription", type="primary", disabled=not recording_url):
    payload = {"recording_url": recording_url}
    if language != "Auto":
        payload["language"] = language
    try:
        with st.spinner("Processing recording via API..."):
            r = requests.post(f"{base}/transcribe", headers=headers, json=payload, timeout=1800)
        if r.status_code >= 400:
            st.error(f"API error {r.status_code}: {r.text}")
        else:
            data = r.json()
            st.session_state["last_result"] = data
            st.success(f"Completed. DB saved: {data.get('database_saved')}")
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")

data = st.session_state.get("last_result")
if data:
    m = data.get("audio_metrics", {})
    v = data.get("vad", {})

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Duration (s)", m.get("duration_seconds", 0))
    k2.metric("Speech (s)", m.get("speech_duration_seconds", 0))
    k3.metric("Non-speech (s)", m.get("non_speech_duration_seconds", 0))
    k4.metric("Speech %", m.get("speech_percentage", 0))
    k5.metric("Longest non-speech (s)", v.get("longest_non_speech_seconds", 0))
    k6.metric("WPM", m.get("words_per_minute", 0))

    st.subheader("Transcript")
    st.text_area("Full transcript", data.get("transcript", ""), height=220)

    st.subheader("Status")
    s1, s2, s3 = st.columns(3)
    s1.write({"call_id": data.get("call_id"), "status": data.get("status"), "language": data.get("language")})
    s2.write({"processing_time_seconds": data.get("processing_time_seconds"), "database_saved": data.get("database_saved")})
    s3.write({"segments": len(data.get("segments", [])), "speech_segments": len(v.get("speech_segments", []))})

    st.subheader("VAD Timeline")
    timeline = []
    for seg in v.get("speech_segments", []):
        timeline.append({"type": "speech", "start": seg["start"], "end": seg["end"], "duration": seg["duration"]})
    for seg in v.get("non_speech_segments", []):
        timeline.append({"type": "non_speech", "start": seg["start"], "end": seg["end"], "duration": seg["duration"]})
    timeline = sorted(timeline, key=lambda x: x["start"])
    if timeline:
        st.dataframe(timeline, use_container_width=True)
        try:
            import pandas as pd
            import altair as alt

            df = pd.DataFrame(timeline)
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("start:Q", title="Seconds"),
                x2="end:Q",
                y=alt.Y("type:N", title=""),
                color=alt.Color("type:N", scale=alt.Scale(domain=["speech", "non_speech"], range=["#2ca02c", "#d62728"])),
                tooltip=["type", "start", "end", "duration"],
            ).properties(height=120)
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            pass

    st.subheader("Timestamped Segments")
    st.dataframe(data.get("segments", []), use_container_width=True)

    st.subheader("Raw JSON")
    st.json(data)

    json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    txt_bytes = (data.get("transcript") or "").encode("utf-8")
    d1, d2 = st.columns(2)
    d1.download_button("Download JSON", data=json_bytes, file_name=f"{data.get('call_id','transcription')}.json", mime="application/json")
    d2.download_button("Download TXT", data=txt_bytes, file_name=f"{data.get('call_id','transcription')}.txt", mime="text/plain")

st.divider()
st.subheader("Fetch existing transcription")
fetch_id = st.text_input("Call ID")
if st.button("Fetch by call_id", disabled=not fetch_id):
    try:
        r = requests.get(f"{base}/transcriptions/{fetch_id}", headers=headers, timeout=60)
        if r.status_code >= 400:
            st.error(f"API error {r.status_code}: {r.text}")
        else:
            st.session_state["last_result"] = r.json()
            st.rerun()
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")
