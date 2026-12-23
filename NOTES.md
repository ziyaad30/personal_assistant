# Development Notes

Last updated: 2026-12-23

## Project direction

This repository now contains a local browser-based personal assistant that combines:
1. PhotoReady chat completions for conversational responses.
2. Pocket TTS for spoken responses.
3. A Flask server and browser UI on port **7000**.

The previous standalone Pocket TTS page is being replaced by the chat application.

## Completed

- [x] Renamed the Flask entry point from `app.py` to `assistant_app.py`.
- [x] Changed the default Flask port to `7000` (override with `FLASK_PORT`).
- [x] Built a dark, restrained chat interface with a left sidebar and bottom composer; avoided the generic centered blue-card layout.
- [x] Added PhotoReady API integration using:
  - Endpoint: `https://api.photoready.ai/chat/v1/completions`
  - Default model: `meta-llama/llama-3.3-70b-instruct`
  - Streaming enabled.
  - The supplied system prompt is sent in both `messages` and the top-level `system` field.
- [x] Added streamed assistant text rendering in the browser.
- [x] Added Pocket TTS speech generation for completed sentences while the assistant response is streaming.
- [x] Reused the existing Pocket TTS configuration: CUDA by default, temperature 0.7, sampler decode steps 5, EOS threshold -3.0, frames after EOS 5, voice state `miles_4.safetensors`.
- [x] Added browser playback through the Web Audio API.
- [x] Initialize the browser AudioContext synchronously on Send to satisfy browser autoplay/user-gesture restrictions.
- [x] Preserved the earlier `output.wav` behavior: spoken audio is written to a temporary WAV and replaces the previous output only after a complete successful response.
- [x] Prepare the temporary WAV before starting the HTTP stream; return a diagnostic JSON error if setup fails, and report unexpected streaming/output failures as SSE errors.
- [x] Wrap the `/chat` SSE generator with Flask `stream_with_context()` because it reads the browser's session while the response is being consumed.
- [x] Added SQLite-backed chat history that survives page reloads and app restarts.
- [x] Added a sidebar chat list, New Chat action, and conversation switching.
- [x] Load the active conversation before enabling Send so edit indexes match the server history.
- [x] Added a system instruction against exclamation marks and a TTS punctuation fallback.
- [x] Added editing of previous user messages. Editing truncates that user message's previous answer and every later message, then requests a replacement answer.
- [x] Made edits transactional: if the replacement API request fails, the previous conversation branch is restored instead of being lost.
- [x] Added a single-response lock because the Pocket TTS model instance is shared.
- [x] Added optional `CHAT_MODEL`, `TTS_VOICE_PATH`, `TTS_OUTPUT_PATH`, `TTS_DEVICE`, `FLASK_HOST`, `FLASK_PORT`, and `FLASK_SECRET_KEY` environment settings.
- [x] Added `requests` to requirements.
- [x] Kept voice/model files out of Git.

## Current files

- `assistant_app.py` — Flask routes, chat API streaming, history/edit handling, Pocket TTS streaming, and browser UI.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and configuration.
- `NOTES.md` — this project handover and test checklist.
- `.gitignore` — excludes local voice states, output audio, environments, and Python cache files.

## Test checklist — still required on the user's machine

- [ ] Install/update requirements in the Pocket TTS environment.
- [ ] Confirm `miles_4.safetensors` is beside `assistant_app.py`, or set `TTS_VOICE_PATH`.
- [ ] Start with `python assistant_app.py` and confirm it listens on port 7000.
- [ ] Send a short prompt and verify text streams into the chat.
- [ ] Verify spoken audio starts sentence-by-sentence before the full reply has completed.
- [ ] Verify `output.wav` is replaced after a successful spoken response and preserved after a failed or interrupted response.
- [ ] Verify multiple sentences, abbreviations, and names containing initials (for example, `Alexander G. Bell`).
- [ ] Verify saved conversations appear in the sidebar after reload and app restart; verify New Chat and switching between chats.
- [ ] Edit an earlier user message and verify its old assistant reply and every later message disappear and are replaced.
- [ ] Verify a failed API request is shown in the UI and does not append a false assistant answer.
- [ ] Verify two simultaneous send attempts are rejected cleanly while one response is active.
- [ ] Test the actual PhotoReady API response format against the provider account. The code supports OpenAI-style `choices[].delta.content` SSE events and the provider-specific event shapes from the supplied example.

## Known limitations / follow-up work

- Chat history is stored in `assistant_chats.sqlite3` beside the application by default. Override with `CHAT_DATABASE_PATH` if desired.
- The PhotoReady request headers must remain exactly as supplied by the user. Do not add Authorization headers or API-key handling unless the user explicitly requests it.
- The current implementation serializes chat responses because speech uses one shared Pocket TTS model. This is intentional for stability.
- Browser audio streaming and actual GPU synthesis have not yet been runtime-tested in this environment.
- [ ] Verify edit rollback in the browser when the upstream API request fails.
- Consider a visible Stop/Cancel response control and a New Chat action.
- Consider persistent chat storage only if requested; do not introduce a database without a reason.
