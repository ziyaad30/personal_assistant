# Personal Assistant

## Pocket TTS Flask streaming interface

A small Flask interface for the Pocket TTS voice state in `miles_4.safetensors`.

### Features

- Loads the Pocket TTS model and voice once at startup.
- Streams generated audio chunks to the browser for playback while synthesis is running.
- Splits text into sentences with NLTK while protecting single-letter initials such as `Alexander G. Bell` and `J. R. R. Tolkien`.
- Writes a 16-bit mono `output.wav` while streaming.
- Replaces the previous `output.wav` only after a successful generation; failed generations leave the previous file intact.
- Allows only one generation at a time because the model instance is shared.

### Files

- `app.py` — Flask application and browser interface.
- `requirements.txt` — Python package requirements.
- `miles_4.safetensors` — your local voice state (not committed).
- `output.wav` — generated audio (not committed).

### Setup (Windows / PowerShell)

Use the Python environment in which Pocket TTS and its PyTorch backend are installed. Install a PyTorch build compatible with your CUDA setup if it is not already installed, then:

```powershell
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

Place `miles_4.safetensors` beside `app.py`, then start the server:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### Configuration

The defaults preserve the supplied script's settings:

- Device: `cuda`
- Temperature: `0.7`
- Sampler decode steps: `5`
- EOS threshold: `-3.0`
- Frames after EOS: `5`
- Voice: `./miles_4.safetensors`
- Output: `./output.wav`

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `TTS_VOICE_PATH` | `miles_4.safetensors` beside app.py | Voice-state file |
| `TTS_OUTPUT_PATH` | `output.wav` beside app.py | Output WAV path |
| `TTS_DEVICE` | `cuda` | PyTorch device |
| `FLASK_HOST` | `127.0.0.1` | Flask bind address |
| `FLASK_PORT` | `5000` | Flask port |

The server is configured with Flask debug mode and the reloader disabled. It is intended for local use, not direct public deployment.
