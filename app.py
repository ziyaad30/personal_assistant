import logging
import os
import re
import tempfile
import threading
import unicodedata
import wave
from pathlib import Path

import nltk
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template_string, request, send_file
from pocket_tts import TTSModel


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
VOICE_PATH = Path(os.environ.get("TTS_VOICE_PATH", BASE_DIR / "miles_4.safetensors"))
OUTPUT_PATH = Path(os.environ.get("TTS_OUTPUT_PATH", BASE_DIR / "output.wav"))

TTS_DEVICE = os.environ.get("TTS_DEVICE", "cuda")
TTS_TEMPERATURE = 0.7
TTS_SAMPLER_DECODE_STEPS = 5
TTS_EOS_THRESHOLD = -3.0
FRAMES_AFTER_EOS = 5

HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLASK_PORT", "5000"))

app = Flask(__name__)
app.logger.setLevel(logging.INFO)

# Pocket TTS streaming is not thread-safe for a shared model.
generation_lock = threading.Lock()


# ---------------------------------------------------------------------
# Load the model and voice once when the application starts
# ---------------------------------------------------------------------

if not VOICE_PATH.is_file():
    raise FileNotFoundError(
        f"Voice state not found: {VOICE_PATH}\n"
        "Place miles_4.safetensors beside app.py or set TTS_VOICE_PATH."
    )

app.logger.info("Loading Pocket TTS model...")
tts_model = TTSModel.load_model(
    temp=TTS_TEMPERATURE,
    sampler_decode_steps=TTS_SAMPLER_DECODE_STEPS,
    eos_threshold=TTS_EOS_THRESHOLD,
)
tts_model.to(TTS_DEVICE)

app.logger.info("Loading voice state from %s", VOICE_PATH)
voice_state = tts_model.get_state_for_audio_prompt(str(VOICE_PATH))
SAMPLE_RATE = int(tts_model.sample_rate)
app.logger.info("Pocket TTS ready (device=%s, sample_rate=%s)", TTS_DEVICE, SAMPLE_RATE)


# ---------------------------------------------------------------------
# Text cleanup and sentence splitting
# ---------------------------------------------------------------------

INITIAL_MARKER = "ZZZINITIALDOTTOKENZZZ"


def clean_text_for_tts(text: str) -> str:
    """Preserve emphasis and clean common Markdown/Unicode formatting."""

    def uppercase_emphasis(match: re.Match) -> str:
        return match.group(1).upper()

    text = re.sub(r"\*([^*]+)\*", uppercase_emphasis, text)
    text = unicodedata.normalize("NFKC", text)

    replacements = {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", "…": "...",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = text.replace("**", "").replace("*", "")
    text = re.sub(r"^#+\s*(.*)$", r"\1.", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[\d.+-]+\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """
    Protect standalone initials before NLTK tokenization:
      Alexander G. Bell
      J. R. R. Tolkien
      George W. Bush
    """

    protected = re.sub(
        r"(?<!\w)([A-Z])\.(?=\s)",
        lambda match: match.group(1) + INITIAL_MARKER,
        text,
    )

    try:
        sentences = nltk.sent_tokenize(protected)
    except LookupError:
        # Fallback if the NLTK Punkt tokenizer data is not installed.
        sentences = re.split(r"(?<=[.!?])\s+", protected)

    return [
        sentence.replace(INITIAL_MARKER, ".").strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ---------------------------------------------------------------------
# TTS streaming and atomic WAV saving
# ---------------------------------------------------------------------

def generate_audio_stream(text: str, temporary_wav: Path):
    """Yield float32 audio chunks while writing the same audio to a WAV."""

    cleaned_text = clean_text_for_tts(text)
    if not cleaned_text:
        raise ValueError("No text to speak.")

    sentences = split_sentences(cleaned_text)
    if not sentences:
        raise ValueError("No speakable sentences were found.")

    total_samples = 0

    with wave.open(str(temporary_wav), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)

        for sentence in sentences:
            app.logger.info("Speaking: %s", sentence)

            for chunk in tts_model.generate_audio_stream(
                model_state=voice_state,
                text_to_generate=sentence,
                frames_after_eos=FRAMES_AFTER_EOS,
                copy_state=True,
            ):
                audio = chunk.detach().float().cpu().numpy()
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)

                if audio.size == 0:
                    continue

                total_samples += int(audio.size)

                pcm16 = (
                    np.clip(audio, -1.0, 1.0) * 32767.0
                ).astype("<i2")
                wav_file.writeframesraw(pcm16.tobytes())

                # Browser playback uses little-endian float32 samples.
                yield audio.astype("<f4", copy=False).tobytes()

    if total_samples == 0:
        raise RuntimeError("Pocket TTS returned no audio.")

    app.logger.info(
        "Generated %.2f seconds of audio.",
        total_samples / SAMPLE_RATE,
    )


# ---------------------------------------------------------------------
# Browser interface
# ---------------------------------------------------------------------

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Miles TTS</title>
<style>
    * { box-sizing: border-box; }
    body {
        margin: 0;
        padding: 36px 20px;
        background: #15171b;
        color: #e8e8e8;
        font-family: Arial, sans-serif;
    }
    main { max-width: 900px; margin: 0 auto; }
    h1 { margin: 0 0 22px; font-size: 25px; }
    textarea {
        display: block;
        width: 100%;
        min-height: 270px;
        padding: 16px;
        resize: vertical;
        color: #f4f4f4;
        background: #22252b;
        border: 1px solid #393d46;
        border-radius: 8px;
        outline: none;
        font: 16px/1.6 Arial, sans-serif;
    }
    textarea:focus { border-color: #77869c; }
    button {
        margin-top: 15px;
        padding: 12px 22px;
        color: white;
        background: #526c91;
        border: 0;
        border-radius: 6px;
        font-size: 15px;
        cursor: pointer;
    }
    button:disabled { opacity: .55; cursor: wait; }
    #status { min-height: 24px; margin-top: 20px; color: #b9c5d5; }
    .saved {
        margin-top: 22px;
        padding: 16px;
        background: #22252b;
        border: 1px solid #343841;
        border-radius: 8px;
    }
    a { color: #91b9ed; }
</style>
</head>
<body>
<main>
    <h1>Miles TTS</h1>
    <textarea id="text" placeholder="Enter text to speak..."></textarea>
    <button id="generate" type="button">Generate &amp; Stream</button>
    <div id="status" role="status">Ready.</div>
    <div class="saved">
        Saved audio: <a href="/output.wav" download="output.wav">output.wav</a>
        <div id="saveStatus" style="margin-top:10px">
            The previous output is kept until a new generation succeeds.
        </div>
    </div>
</main>

<script>
const button = document.getElementById("generate");
const statusEl = document.getElementById("status");
const saveStatus = document.getElementById("saveStatus");

button.addEventListener("click", generateSpeech);

async function generateSpeech() {
    const text = document.getElementById("text").value;
    if (!text.trim()) {
        statusEl.textContent = "Please enter some text.";
        return;
    }

    button.disabled = true;
    statusEl.textContent = "Connecting to TTS...";
    saveStatus.textContent = "Generating a new output file...";

    let audioContext = null;

    try {
        audioContext = new AudioContext();
        await audioContext.resume();

        const response = await fetch("/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        if (!response.ok) {
            const message = await response.text();
            throw new Error(message || ("HTTP " + response.status));
        }

        const sampleRate = Number(response.headers.get("X-Sample-Rate"));
        if (!sampleRate) {
            throw new Error("The server did not provide an audio sample rate.");
        }

        const reader = response.body.getReader();
        let pending = new Uint8Array(0);
        let nextStart = audioContext.currentTime + 0.12;
        let samplesScheduled = 0;

        statusEl.textContent = "Generating and streaming...";

        while (true) {
            const result = await reader.read();
            if (result.done) break;

            const combined = new Uint8Array(pending.length + result.value.length);
            combined.set(pending);
            combined.set(result.value, pending.length);

            const usableLength = combined.length - (combined.length % 4);
            if (usableLength === 0) {
                pending = combined;
                continue;
            }

            const aligned = combined.slice(0, usableLength);
            pending = combined.slice(usableLength);

            const samples = new Float32Array(
                aligned.buffer,
                aligned.byteOffset,
                aligned.byteLength / 4
            );

            const buffer = audioContext.createBuffer(1, samples.length, sampleRate);
            buffer.copyToChannel(samples, 0);

            const source = audioContext.createBufferSource();
            source.buffer = buffer;
            source.connect(audioContext.destination);

            nextStart = Math.max(nextStart, audioContext.currentTime + 0.025);
            source.start(nextStart);
            nextStart += buffer.duration;

            samplesScheduled += samples.length;
            statusEl.textContent =
                "Streaming: " + (samplesScheduled / sampleRate).toFixed(1) + " seconds";
        }

        if (pending.length !== 0) {
            throw new Error("The audio stream ended with an incomplete sample.");
        }

        statusEl.textContent = "Generation complete.";
        saveStatus.textContent = "output.wav has been replaced successfully.";

    } catch (error) {
        console.error(error);
        statusEl.textContent = "Generation failed: " + error.message;
        saveStatus.textContent = "The previous output.wav was preserved.";
    } finally {
        if (audioContext) {
            await audioContext.close().catch(() => {});
        }
        button.disabled = false;
    }
}
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE)


# ---------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------

@app.post("/generate")
def generate():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please enter some text."}), 400

    if not generation_lock.acquire(blocking=False):
        return jsonify({"error": "A generation is already running."}), 409

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".output_",
        suffix=".tmp.wav",
        dir=str(OUTPUT_PATH.parent),
    )
    os.close(file_descriptor)
    temporary_wav = Path(temporary_name)

    def response_body():
        try:
            yield from generate_audio_stream(text, temporary_wav)

            # Replace output.wav only after the complete WAV has been written.
            os.replace(temporary_wav, OUTPUT_PATH)
            app.logger.info("Saved %s", OUTPUT_PATH)

        except GeneratorExit:
            app.logger.info("Client disconnected; response generation stopped.")
            raise

        except Exception:
            app.logger.exception("TTS generation failed.")
            # Propagate the failure so the browser does not report false success.
            raise

        finally:
            try:
                temporary_wav.unlink(missing_ok=True)
            finally:
                generation_lock.release()

    return Response(
        response_body(),
        mimetype="application/octet-stream",
        headers={
            "X-Sample-Rate": str(SAMPLE_RATE),
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
        },
        direct_passthrough=True,
    )


@app.get("/output.wav")
def saved_output():
    if not OUTPUT_PATH.is_file():
        abort(404, description="No generated output.wav exists yet.")

    return send_file(
        OUTPUT_PATH,
        mimetype="audio/wav",
        as_attachment=False,
        conditional=True,
        download_name="output.wav",
    )


if __name__ == "__main__":
    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False,
    )
