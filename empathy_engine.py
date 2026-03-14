"""
Empathy Engine - Emotion-Aware Text-to-Speech Service
Detects emotion from input text and modulates vocal parameters accordingly.
"""

import sys
import os
import re
from transformers import pipeline
from gtts import gTTS
import tempfile
import subprocess

# ─── Emotion → Voice Parameter Mapping ───────────────────────────────────────
# Each emotion maps to: (rate_factor, pitch_shift_semitones, volume_factor, description)
# rate_factor: 1.0 = normal, >1 = faster, <1 = slower
# pitch_shift: semitones relative to baseline (used via ffmpeg)
# volume_factor: 1.0 = normal
EMOTION_VOICE_MAP = {
    "joy": {
        "rate": 1.20,
        "pitch": 2,
        "volume": 1.15,
        "label": "Positive / Happy",
        "description": "Upbeat, faster, slightly higher pitch",
    },
    "surprise": {
        "rate": 1.10,
        "pitch": 3,
        "volume": 1.10,
        "label": "Surprised / Inquisitive",
        "description": "Notably higher pitch, slightly faster",
    },
    "anger": {
        "rate": 1.15,
        "pitch": -1,
        "volume": 1.25,
        "label": "Negative / Frustrated",
        "description": "Louder, slightly faster, lower pitch",
    },
    "disgust": {
        "rate": 0.90,
        "pitch": -2,
        "volume": 1.10,
        "label": "Negative / Disgusted",
        "description": "Slower, lower pitch, slightly louder",
    },
    "fear": {
        "rate": 1.25,
        "pitch": 1,
        "volume": 0.90,
        "label": "Fearful / Anxious",
        "description": "Faster delivery, slightly quieter",
    },
    "sadness": {
        "rate": 0.80,
        "pitch": -3,
        "volume": 0.85,
        "label": "Negative / Sad",
        "description": "Slow, low pitch, quieter — reflective tone",
    },
    "neutral": {
        "rate": 1.00,
        "pitch": 0,
        "volume": 1.00,
        "label": "Neutral",
        "description": "Baseline delivery, no modulation",
    },
}

# Intensity scaling: stronger emotion → exaggerate parameters more
def apply_intensity(params: dict, score: float) -> dict:
    """
    Scale vocal parameters by emotion confidence score.
    score ∈ [0, 1]. A score of 1.0 = full modulation, 0.5 = half modulation.
    """
    baseline_rate   = 1.0
    baseline_pitch  = 0
    baseline_volume = 1.0

    rate_delta   = (params["rate"]   - baseline_rate)   * score
    pitch_delta  = (params["pitch"]  - baseline_pitch)  * score
    volume_delta = (params["volume"] - baseline_volume) * score

    return {
        **params,
        "rate":   round(baseline_rate   + rate_delta,   3),
        "pitch":  round(baseline_pitch  + pitch_delta,  2),
        "volume": round(baseline_volume + volume_delta, 3),
    }


# ─── Emotion Detection ────────────────────────────────────────────────────────
def detect_emotion(text: str) -> tuple[str, float, list]:
    """
    Uses a Hugging Face transformer model to classify emotions.
    Returns (dominant_emotion_label, confidence_score, all_results).
    Supports 7 classes: joy, surprise, anger, disgust, fear, sadness, neutral
    """
    classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
        truncation=True,
    )
    results = classifier(text)[0]                    # list of {label, score}
    results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    top = results_sorted[0]
    return top["label"].lower(), top["score"], results_sorted


# ─── TTS + Audio Modulation ───────────────────────────────────────────────────
def text_to_speech_modulated(text: str, params: dict, output_path: str) -> str:
    """
    1. Generate baseline TTS with gTTS → tmp .mp3
    2. Use ffmpeg to apply rate (atempo), pitch shift (asetrate+aresample), volume (volume filter)
    3. Save final file to output_path
    """
    # Step 1: baseline TTS
    tts = gTTS(text=text, lang="en", slow=False)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name
    tts.save(tmp_path)

    # Step 2: build ffmpeg filter chain
    rate   = params["rate"]
    pitch  = params["pitch"]   # semitones
    volume = params["volume"]

    # atempo must be between 0.5 and 2.0
    rate = max(0.5, min(2.0, rate))

    # Pitch shift via sample-rate trick:
    # new_sample_rate = original_rate * 2^(semitones/12)
    import math
    base_sr  = 24000
    shift_sr = int(base_sr * (2 ** (pitch / 12)))

    filters = (
        f"asetrate={shift_sr},"
        f"aresample={base_sr},"
        f"atempo={rate},"
        f"volume={volume}"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_path,
        "-af", filters,
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(tmp_path)

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg error:\n{result.stderr}")

    return output_path


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def run_empathy_engine(text: str, output_path: str = "output.mp3") -> dict:
    print("\n╔══════════════════════════════════════════╗")
    print("║         🎙  EMPATHY ENGINE  🎙            ║")
    print("╚══════════════════════════════════════════╝")
    print(f"\n📝 Input text: \"{text}\"\n")

    # 1. Detect emotion
    print("🔍 Detecting emotion...")
    emotion, score, all_scores = detect_emotion(text)
    params_base = EMOTION_VOICE_MAP.get(emotion, EMOTION_VOICE_MAP["neutral"])

    print(f"\n🎭 Detected Emotion : {params_base['label']} ({emotion})")
    print(f"📊 Confidence       : {score:.1%}")
    print("\n📈 All emotion scores:")
    for r in all_scores:
        bar = "█" * int(r["score"] * 30)
        print(f"   {r['label']:12s} {r['score']:.2%}  {bar}")

    # 2. Apply intensity scaling
    params = apply_intensity(params_base, score)

    print(f"\n🔊 Voice Parameters (intensity-scaled to {score:.0%} confidence):")
    print(f"   Rate   : {params['rate']}x  ({params_base['description']})")
    print(f"   Pitch  : {params['pitch']:+.2f} semitones")
    print(f"   Volume : {params['volume']}x")

    # 3. Generate modulated speech
    print(f"\n🎵 Generating audio → {output_path} ...")
    text_to_speech_modulated(text, params, output_path)

    print(f"✅ Done! Audio saved to: {os.path.abspath(output_path)}\n")

    return {
        "emotion": emotion,
        "label": params_base["label"],
        "confidence": score,
        "voice_params": params,
        "output_file": output_path,
    }


# ─── CLI Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python empathy_engine.py \"Your text here\" [output.mp3]")
        sys.exit(1)

    input_text  = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.mp3"
    run_empathy_engine(input_text, output_file)
