# 🎙️ Empathy Engine — Emotion-Aware Text-to-Speech

> **Challenge 1: The Empathy Engine: Giving AI a Human Voice**  
> Darwix AI — AI Intern Assignment

---

## 📖 Project Description

**Empathy Engine** is a service that dynamically modulates the vocal characteristics of synthesized speech based on the detected emotion in the input text. Instead of flat, robotic TTS output, the engine analyzes text sentiment, classifies it into one of **7 emotion categories**, and adjusts **rate, pitch, and volume** in real time to produce emotionally resonant audio.

For example:
- *"I just got the job! This is the best day of my life!"* → **joyful voice**: faster, higher pitch, louder
- *"I can't believe they fired me. I feel so lost."* → **sad voice**: slower, lower pitch, quieter
- *"This is absolutely unacceptable!"* → **angry voice**: loud, slightly faster, deeper

---

## 🏗️ Architecture Overview

```
Input Text
    │
    ▼
┌─────────────────────────────────┐
│  Emotion Detection              │
│  (DistilRoBERTa, 7 classes)     │
│  → emotion label + confidence   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Emotion → Voice Mapping        │
│  + Intensity Scaling            │
│  → rate, pitch, volume params   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  TTS Generation (gTTS)          │
│  + ffmpeg Audio Modulation      │
│  → .mp3 output file             │
└─────────────────────────────────┘
```

---

## ✅ Core Features (All Requirements Met)

| Requirement | Implementation |
|---|---|
| Text input via CLI or API | ✅ Both CLI (`empathy_engine.py`) and REST API (`app.py`) |
| Emotion detection (≥3 categories) | ✅ **7 categories**: joy, surprise, anger, disgust, fear, sadness, neutral |
| Vocal parameter modulation (≥2 params) | ✅ **3 parameters**: rate, pitch, volume |
| Emotion-to-Voice mapping logic | ✅ `EMOTION_VOICE_MAP` with intensity scaling |
| Playable audio output (.mp3) | ✅ gTTS + ffmpeg pipeline outputs `.mp3` |

---

## 🌟 Bonus Features Implemented

- **Granular Emotions**: 7 distinct emotion classes (not just pos/neg/neutral)
- **Intensity Scaling**: Confidence score modulates parameter magnitude — a 95% confident "joy" has more pitch shift than a 55% confident one
- **Web Interface**: Full FastAPI app with a clean browser UI (`/`) and REST API (`/synthesize`)

---

## 🔧 Emotion → Voice Parameter Design

| Emotion | Rate | Pitch (semitones) | Volume | Rationale |
|---|---|---|---|---|
| **Joy** | 1.20× | +2 | 1.15× | Upbeat, energetic speech |
| **Surprise** | 1.10× | +3 | 1.10× | Exclamatory, higher pitch |
| **Anger** | 1.15× | −1 | 1.25× | Loud, forceful delivery |
| **Disgust** | 0.90× | −2 | 1.10× | Slow, contemptuous tone |
| **Fear** | 1.25× | +1 | 0.90× | Fast, hushed delivery |
| **Sadness** | 0.80× | −3 | 0.85× | Slow, low, soft voice |
| **Neutral** | 1.00× | 0 | 1.00× | Flat baseline |

**Intensity Scaling formula:**
```
final_param = baseline + (emotion_delta × confidence_score)
```
So if joy has rate=1.20 and confidence=0.80, final rate = 1.0 + (0.20 × 0.80) = **1.16×**

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10+
- `ffmpeg` installed and on PATH

**Install ffmpeg:**
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows: download from https://ffmpeg.org/download.html
```

### 1. Clone / Download the project

```bash
git clone <your-repo-url>
cd empathy_engine
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate:
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will download the ~300 MB DistilRoBERTa model from Hugging Face. Subsequent runs use the cached model.

---

## 💻 Usage

### Option A: CLI (Command Line)

```bash
python empathy_engine.py "Your text here" [optional_output.mp3]
```

**Examples:**
```bash
# Happy text
python empathy_engine.py "I just got promoted! This is amazing news!" happy_output.mp3

# Sad text
python empathy_engine.py "I lost my best friend today. Nothing feels right." sad_output.mp3

# Angry text
python empathy_engine.py "This is completely unacceptable! I demand answers!" angry.mp3

# Neutral text
python empathy_engine.py "The meeting is scheduled for 3pm tomorrow." neutral.mp3
```

**Sample output:**
```
╔══════════════════════════════════════════╗
║         🎙  EMPATHY ENGINE  🎙            ║
╚══════════════════════════════════════════╝

📝 Input text: "I just got promoted! This is amazing!"

🔍 Detecting emotion...

🎭 Detected Emotion : Positive / Happy (joy)
📊 Confidence       : 94.2%

📈 All emotion scores:
   joy          94.20%  ██████████████████████████████
   surprise      3.10%  █
   neutral       1.40%  
   ...

🔊 Voice Parameters (intensity-scaled to 94% confidence):
   Rate   : 1.188x  (Upbeat, faster, slightly higher pitch)
   Pitch  : +1.88 semitones
   Volume : 1.141x

🎵 Generating audio → happy_output.mp3 ...
✅ Done! Audio saved to: /path/to/happy_output.mp3
```

### Option B: Web API (FastAPI)

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser for the UI.

#### REST API Endpoints

**POST `/synthesize`**
```bash
curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "I just got promoted! This is the best day of my life!"}'
```

Response:
```json
{
  "emotion": "joy",
  "label": "Positive / Happy",
  "confidence": 0.942,
  "voice_params": { "rate": 1.188, "pitch": 1.88, "volume": 1.141 },
  "description": "Upbeat, faster, slightly higher pitch",
  "audio_url": "/audio/abc123.mp3"
}
```

**GET `/emotions`** — List all emotions and their configurations

**GET `/audio/{filename}`** — Download/play a generated audio file

---

## 🛠️ Technical Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Emotion Detection | `j-hartmann/emotion-english-distilroberta-base` (HuggingFace) |
| TTS Engine | `gTTS` (Google Text-to-Speech) |
| Audio Modulation | `ffmpeg` (atempo, asetrate, aresample, volume filters) |
| Web Framework | `FastAPI` + `uvicorn` |
| Model inference | `transformers` pipeline |

---

## 📁 Project Structure

```
empathy_engine/
├── empathy_engine.py   # Core logic: emotion detection + TTS modulation
├── app.py              # FastAPI web interface + REST API
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── audio_outputs/      # Generated .mp3 files (created at runtime)
```

---

## 🔮 Design Decisions

1. **Model choice**: `j-hartmann/emotion-english-distilroberta-base` was chosen for its 7-class granularity (vs simple pos/neg), high accuracy, and small size (~300 MB).

2. **Pitch shifting via ffmpeg**: `gTTS` doesn't support native pitch control, so we use `asetrate` (resample trick) + `aresample` to shift pitch cleanly without chipmunk artifacts.

3. **Intensity scaling**: Rather than binary emotion detection, the confidence score (0–1) smoothly scales how much each parameter deviates from baseline — a borderline "angry" text speaks only slightly differently from neutral, while a clearly enraged text gets full modulation.

4. **gTTS over pyttsx3**: gTTS produces more natural baseline speech. pyttsx3 is offline but robotic. For production, ElevenLabs API would be ideal.
