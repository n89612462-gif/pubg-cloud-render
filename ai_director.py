#!/usr/bin/env python3
import argparse
import array
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STYLES_FILE = BASE_DIR / "styles_library.json"
DEFAULT_SCRIPT_FILE = BASE_DIR / "montage_script.txt"
DEFAULT_STYLE_FILE = BASE_DIR / "montage_style.txt"


def load_styles() -> dict:
    if not STYLES_FILE.exists():
        raise FileNotFoundError(f"Missing {STYLES_FILE}")
    return json.loads(STYLES_FILE.read_text(encoding="utf-8"))


def get_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return 0.0
    try:
        return max(0.0, float(r.stdout.strip()))
    except ValueError:
        return 0.0


def extract_audio_rms_per_sec(video_path: Path, sample_rate: int = 8000) -> list[dict]:
    """يستخرج طاقة الصوت (RMS) لكل ثانية بسرعة عالية على CPU دون GPU."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return []

    samples = array.array("h")
    usable = len(r.stdout) - (len(r.stdout) % 2)
    samples.frombytes(r.stdout[:usable])
    if sys.byteorder != "little":
        samples.byteswap()

    step = sample_rate
    scores = []
    max_rms = 1.0
    for sec, i in enumerate(range(0, len(samples), step)):
        chunk = samples[i:i + step]
        if not chunk:
            break
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
        if rms > max_rms:
            max_rms = rms
        scores.append((sec, rms))

    return [
        {"t": sec, "energy": round(rms / max_rms, 4)}
        for sec, rms in scores
    ]


def build_local_edl(duration: float, timeline: list[dict], style: dict, max_clips: int) -> list[dict]:
    """مولد EDL محلي بالاعتماد على Score Curve للقمم الصوتية."""
    if not timeline:
        end = round(min(duration, style.get("max_clip_sec", 4.0)) or 4.0, 2)
        return [{
            "start": 0.0,
            "end": end,
            "role": "hook",
            "speed": style.get("speed_normal", 1.0),
            "zoom": style.get("zoom_punch", 1.05),
            "lowpass": style.get("lowpass_on_slowmo", False),
            "shake": style.get("shake_on_peak", False),
            "flash": style.get("flash_cut", False),
            "sfx": (style.get("sfx") or ["whoosh"])[0],
            "reason": "no_audio_fallback",
        }]

    ranked = sorted(timeline, key=lambda x: x["energy"], reverse=True)
    min_len = float(style.get("min_clip_sec", 2.0))
    max_len = float(style.get("max_clip_sec", 4.5))
    selected = []

    for point in ranked:
        if len(selected) >= max_clips:
            break
        t = float(point["t"])
        start = round(max(0.0, t - min_len * 0.45), 2)
        end = round(min(duration if duration > 0 else t + max_len, start + max_len), 2)
        if end - start < min(1.0, min_len):
            continue
        if any(not (end <= s["start"] + 0.2 or start >= s["end"] - 0.2) for s in selected):
            continue
        selected.append({
            "start": start,
            "end": end,
            "score": point["energy"],
        })

    # وضع أعلى لقطة كـ Hook في البداية ثم ترتيب الباقي زمنياً
    if not selected:
        return []
    hook = selected[0]
    rest = sorted(selected[1:], key=lambda x: x["start"])
    ordered = [hook] + rest

    edl = []
    sfx_list = style.get("sfx") or ["whoosh"]
    for idx, seg in enumerate(ordered):
        is_hook = idx == 0
        is_peak = seg["score"] >= 0.72
        edl.append({
            "start": seg["start"],
            "end": seg["end"],
            "role": "hook" if is_hook else ("peak_action" if is_peak else "cut"),
            "speed": style.get("speed_peak", 0.35) if (is_peak and not is_hook) else style.get("speed_normal", 1.0),
            "zoom": style.get("zoom_punch", 1.08) if (is_hook or is_peak) else 1.0,
            "lowpass": bool(style.get("lowpass_on_slowmo", False) and is_peak and not is_hook),
            "shake": bool(style.get("shake_on_peak", False) and is_peak),
            "flash": bool(style.get("flash_cut", False) and is_peak),
            "sfx": sfx_list[idx % len(sfx_list)],
            "score": seg["score"],
        })
    return edl


def call_gemini_director(
    api_key: str,
    model: str,
    duration: float,
    timeline: list[dict],
    style_key: str,
    style: dict,
    script_text: str,
    max_clips: int,
) -> list[dict] | None:
    """يرسل فقط قمم الصوت (JSON صغير) + الأسلوب + السكريبت لنموذج Gemini لإرجاع edl.json."""
    top_peaks = sorted(timeline, key=lambda x: x["energy"], reverse=True)[:40]
    top_peaks = sorted(top_peaks, key=lambda x: x["t"])

    prompt = (
        "أنت مخرج مونتاج محترف. أرجع JSON Array فقط (بدون Markdown أو شرح) "
        f"بحد أقصى {max_clips} لقطات لا تتجاوز مدة الفيديو ({duration:.2f} ثانية).\n"
        f"الأسلوب المختار: {style_key} => {json.dumps(style, ensure_ascii=False)}\n"
        f"تعليمات المستخدم: {script_text or 'اختر أقوى اللحظات تلقائياً'}\n"
        f"قمم الصوت (t بالثواني, energy من 0 إلى 1): {json.dumps(top_peaks)}\n"
        "كل عنصر في المصفوفة يجب أن يحتوي على المفاتيح: "
        "start (number), end (number), role (hook|peak_action|cut), speed (number), "
        "zoom (number), lowpass (bool), shake (bool), flash (bool), sfx (string)."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            return None
        clean = []
        for item in parsed[:max_clips]:
            s = max(0.0, float(item.get("start", 0)))
            e = min(duration if duration > 0 else float(item.get("end", s + 2.0)), float(item.get("end", s + 2.0)))
            if e - s < 0.6:
                continue
            clean.append({
                "start": round(s, 2),
                "end": round(e, 2),
                "role": str(item.get("role", "cut")),
                "speed": round(float(item.get("speed", style.get("speed_normal", 1.0))), 2),
                "zoom": round(float(item.get("zoom", 1.0)), 2),
                "lowpass": bool(item.get("lowpass", False)),
                "shake": bool(item.get("shake", False)),
                "flash": bool(item.get("flash", False)),
                "sfx": str(item.get("sfx", "whoosh")),
            })
        return clean or None
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="VideoStudio AI Director -> edl.json")
    ap.add_argument("--input", required=True, help="Path to input video")
    ap.add_argument("--style", default="", help="Style key from styles_library.json")
    ap.add_argument("--script", default="", help="Montage script text (overrides montage_script.txt)")
    ap.add_argument("--output", default="edl.json", help="Output EDL JSON path")
    ap.add_argument("--max-clips", type=int, default=8)
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    args = ap.parse_args()

    video_path = Path(args.input)
    if not video_path.exists():
        print(f"ERROR: input not found: {video_path}", file=sys.stderr)
        return 1

    styles = load_styles()
    style_key = args.style.strip() or (
        DEFAULT_STYLE_FILE.read_text(encoding="utf-8").strip() if DEFAULT_STYLE_FILE.exists() else "gaming_velocity"
    )
    if style_key not in styles:
        style_key = "gaming_velocity"
    style = styles[style_key]

    script_text = args.script.strip() or (
        DEFAULT_SCRIPT_FILE.read_text(encoding="utf-8").strip() if DEFAULT_SCRIPT_FILE.exists() else ""
    )

    duration = get_duration(video_path)
    timeline = extract_audio_rms_per_sec(video_path)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    engine = "local_score_curve"
    edl = None
    if api_key and timeline:
        edl = call_gemini_director(api_key, args.model, duration, timeline, style_key, style, script_text, args.max_clips)
        if edl:
            engine = f"gemini:{args.model}"

    if not edl:
        edl = build_local_edl(duration, timeline, style, args.max_clips)

    result = {
        "input": str(video_path),
        "duration_sec": round(duration, 2),
        "style_key": style_key,
        "style": style,
        "engine": engine,
        "script_used": script_text,
        "clips": edl,
    }

    out_path = Path(args.output)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK: wrote {out_path} | engine={engine} | style={style_key} | clips={len(edl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
