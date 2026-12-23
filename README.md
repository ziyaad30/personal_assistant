# Personal Assistant

A local Flask chat interface that connects to the PhotoReady chat completions API and Pocket TTS.

## Features

- Conversational chat with streamed assistant text.
- Pocket TTS speaks completed sentences while the assistant continues generating its reply.
- Browser audio playback; no desktop audio playback dependency.
- Saves the assistant's spoken response to `output.wav`, replacing the previous file only after a complete successful response.
- Edit any previous user message. The edited message replaces the old one and all later conversation messages are discarded before the new answer is generated.
- Per-browser conversation history, with the system prompt sent separately on every API request.
- Dark, left-aligned interface with a sidebar and a bottom composer (no default centered landing-page layout).
- One active response at a time because the Pocket TTS model is shared.

## Setup (Windows / PowerShell)

Use the Python environment where Pocket TTS and a compatible PyTorch backend are installed. Install a CUDA-compatible PyTorch build if needed, then:

```powershell
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

Place your `miles_4.safetensors` voice state beside `assistant_app.py`.

Start the app:

```powershell
python assistant_app.py
```

Open [http://127.0.0.1:7000](http://127.0.0.1:7000).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `TTS_VOICE_PATH` | `miles_4.safetensors` beside assistant_app.py | Pocket TTS voice state |
| `TTS_OUTPUT_PATH` | `output.wav` beside assistant_app.py | Saved assistant speech WAV |
| `TTS_DEVICE` | `cuda` | PyTorch device |
| `FLASK_HOST` | `127.0.0.1` | Flask bind address |
| `FLASK_PORT` | `7000` | Flask port |
| `CHAT_MODEL` | `meta-llama/llama-3.3-70b-instruct` | Chat model |
| `PHOTO_READY_API_KEY` | unset | Optional Bearer token, if your API account requires one |
| `FLASK_SECRET_KEY` | random per process | Flask session-cookie signing key |

The API endpoint and conversational system prompt are defined in `assistant_app.py`. The app uses the supplied PhotoReady request format and does not assume an API key is required.

## Notes

- The voice file is intentionally not committed to Git.
- The system prompt is included as both the first message and the top-level `system` field, matching the supplied client.
- Chat history is held in server memory and is lost when the Flask process restarts.
- The development server runs with debug mode and the reloader disabled. Keep it bound to localhost unless you deliberately configure secure remote access.
- See [NOTES.md](NOTES.md) for implementation status and the remaining test checklist.
