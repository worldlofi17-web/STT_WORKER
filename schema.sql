-- MySQL schema for BPO STT Worker.
-- The app auto-creates the database and table on startup (see init_db in main.py),
-- but you can also run this manually.

CREATE DATABASE IF NOT EXISTS stt_worker
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE stt_worker;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
