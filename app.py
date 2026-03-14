"""
Empathy Engine — FastAPI Web Interface
Run: uvicorn app:app --reload
"""

import os
import uuid
import tempfile
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from empathy_engine import run_empathy_engine, EMOTION_VOICE_MAP

app = FastAPI(
    title="Empathy Engine API",
    description="Emotion-aware Text-to-Speech service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = "audio_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class TTSRequest(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
def home():
    """Simple web UI."""
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Empathy Engine 🎙️</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', sans-serif;
      background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #eee;
    }
    .card {
      background: rgba(255,255,255,0.07);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.15);
      border-radius: 20px;
      padding: 40px;
      width: 600px;
      max-width: 95vw;
    }
    h1 { font-size: 2rem; text-align: center; margin-bottom: 8px; }
    .subtitle { text-align: center; color: #aaa; margin-bottom: 28px; font-size: 0.95rem; }
    textarea {
      width: 100%; height: 130px; padding: 14px;
      background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2);
      border-radius: 12px; color: #fff; font-size: 1rem; resize: vertical;
    }
    textarea::placeholder { color: #888; }
    button {
      margin-top: 16px; width: 100%; padding: 14px;
      background: linear-gradient(90deg, #e94560, #c62a70);
      border: none; border-radius: 12px; color: #fff;
      font-size: 1.1rem; font-weight: 600; cursor: pointer;
      transition: opacity 0.2s;
    }
    button:hover { opacity: 0.88; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #result { margin-top: 24px; display: none; }
    .emotion-badge {
      display: inline-block; padding: 6px 14px;
      border-radius: 20px; font-weight: 700;
      background: rgba(233,69,96,0.3); border: 1px solid #e94560;
      margin-bottom: 14px; font-size: 0.95rem;
    }
    .params-grid {
      display: grid; grid-template-columns: 1fr 1fr 1fr;
      gap: 12px; margin: 14px 0;
    }
    .param-box {
      background: rgba(255,255,255,0.08); border-radius: 10px;
      padding: 12px; text-align: center;
    }
    .param-box .val { font-size: 1.4rem; font-weight: 700; color: #e94560; }
    .param-box .name { font-size: 0.75rem; color: #aaa; margin-top: 4px; }
    audio { width: 100%; margin-top: 16px; border-radius: 10px; }
    .error { color: #ff6b6b; margin-top: 14px; text-align: center; }
    .loading { text-align: center; color: #aaa; margin-top: 14px; }
  </style>
</head>
<body>
<div class="card">
  <h1>🎙️ Empathy Engine</h1>
  <p class="subtitle">Emotion-aware Text-to-Speech — AI that speaks with feeling</p>

  <textarea id="textInput" placeholder="Enter any text... e.g. 'I just got promoted! This is the best day of my life!'"></textarea>
  <button id="generateBtn" onclick="generate()">🔊 Generate Speech</button>

  <div id="loading" class="loading" style="display:none;">⏳ Detecting emotion &amp; generating audio…</div>
  <div id="error" class="error" style="display:none;"></div>

  <div id="result">
    <div class="emotion-badge" id="emotionLabel"></div>
    <div id="emotionDesc" style="color:#bbb; font-size:0.9rem; margin-bottom:10px;"></div>
    <div class="params-grid">
      <div class="param-box">
        <div class="val" id="pRate">—</div>
        <div class="name">RATE</div>
      </div>
      <div class="param-box">
        <div class="val" id="pPitch">—</div>
        <div class="name">PITCH (semitones)</div>
      </div>
      <div class="param-box">
        <div class="val" id="pVol">—</div>
        <div class="name">VOLUME</div>
      </div>
    </div>
    <audio id="audioPlayer" controls></audio>
  </div>
</div>

<script>
async function generate() {
  const text = document.getElementById('textInput').value.trim();
  if (!text) return;

  document.getElementById('generateBtn').disabled = true;
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').style.display = 'none';
  document.getElementById('loading').style.display = 'block';

  try {
    const res = await fetch('/synthesize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Unknown error');
    }
    const data = await res.json();
    document.getElementById('emotionLabel').textContent =
      `🎭 ${data.label} (${(data.confidence * 100).toFixed(1)}% confidence)`;
    document.getElementById('emotionDesc').textContent = data.description;
    document.getElementById('pRate').textContent  = data.voice_params.rate + '×';
    document.getElementById('pPitch').textContent = (data.voice_params.pitch >= 0 ? '+' : '') + data.voice_params.pitch.toFixed(2);
    document.getElementById('pVol').textContent   = data.voice_params.volume + '×';
    document.getElementById('audioPlayer').src = data.audio_url + '?t=' + Date.now();
    document.getElementById('result').style.display = 'block';
  } catch (e) {
    document.getElementById('error').textContent = '⚠️ ' + e.message;
    document.getElementById('error').style.display = 'block';
  } finally {
    document.getElementById('loading').style.display = 'none';
    document.getElementById('generateBtn').disabled = false;
  }
}

document.getElementById('textInput').addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') generate();
});
</script>
</body>
</html>
"""
    return HTMLResponse(content=html)


@app.post("/synthesize")
def synthesize(req: TTSRequest):
    """
    Accept text, detect emotion, modulate TTS, return audio URL + metadata.
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    filename = f"{uuid.uuid4().hex}.mp3"
    output_path = os.path.join(OUTPUT_DIR, filename)

    try:
        result = run_empathy_engine(req.text, output_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    emotion = result["emotion"]
    params_meta = EMOTION_VOICE_MAP.get(emotion, EMOTION_VOICE_MAP["neutral"])

    return {
        "emotion": result["emotion"],
        "label": result["label"],
        "confidence": result["confidence"],
        "voice_params": result["voice_params"],
        "description": params_meta["description"],
        "audio_url": f"/audio/{filename}",
    }


@app.get("/audio/{filename}")
def get_audio(filename: str):
    """Serve the generated audio file."""
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/emotions")
def list_emotions():
    """List all supported emotions and their voice configurations."""
    return {
        emotion: {
            "label": cfg["label"],
            "description": cfg["description"],
            "rate": cfg["rate"],
            "pitch": cfg["pitch"],
            "volume": cfg["volume"],
        }
        for emotion, cfg in EMOTION_VOICE_MAP.items()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
