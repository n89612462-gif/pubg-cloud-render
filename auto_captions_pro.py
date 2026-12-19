#!/usr/bin/env python3
import os
import re
import json
import time
import subprocess
import click

BASE_DIR = os.path.expanduser("~/VideoStudio")
WHISPER_BIN = os.path.join(BASE_DIR, "asr", "whisper.cpp", "build", "bin", "whisper-cli")
MODELS_DIR = os.path.join(BASE_DIR, "asr", "whisper.cpp", "models")
FONTS_DIR = os.path.join(BASE_DIR, "fonts")

FONT_NAMES = {
    "cairo": "Cairo",
    "tajawal": "Tajawal",
    "changa": "Changa",
    "montserrat": "Montserrat",
    "naskh": "Noto Naskh Arabic",
}

# قاموس تصحيح تلقائي للأخطاء الشائعة في تفريغ اللهجات العربية
COMMON_ARABIC_FIXES = [
    (r"\bانفاته\b", "إن فاته"),
    (r"\bانك\b", "إنك"),
    (r"\bاني\b", "إني"),
    (r"\bانت\b", "إنت"),
    (r"\bايه\b", "إيه"),
    (r"\bالراجل\b", "الراجل"),
    (r"\bالرجل\b", "الراجل"),
    (r"\bوانبصد\b", "وانبسط"),
    (r"\bفرحو\b", "فرحه"),
    (r"\bتحسيسه\b", "تحسسه"),
    (r"\bتحسيسوش\b", "تحسسوش"),
    (r"\bتبقى اش\b", "تبقاش"),
    (r"\bمعا بيها\b", "معاه بيه"),
    (r"\bعلي الفرح\b", "عليه الفرحة"),
    # منع هلوسة تكرار نفس الكلمة أكثر من مرتين في الكلام السريع
    (r"\b(\S+)(\s+\1){2,}\b", r"\1 \1"),
]

def get_best_model(model_tier):
    m_med = os.path.join(MODELS_DIR, "ggml-medium-q5_0.bin")
    m_sml = os.path.join(MODELS_DIR, "ggml-small-q5_1.bin")
    if model_tier == "medium" and os.path.exists(m_med):
        return m_med
    return m_sml

def format_ass_time(seconds):
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def is_arabic_text(text):
    return bool(re.search(r"[\u0600-\u06FF]", text))

def normalize_and_proofread_arabic(text):
    """تنظيف وتصحيح لغوي تلقائي للنص العربي قبل التقسيم"""
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"[،,\.؟\?!؛:]+$", "", t).strip()
    for pattern, repl in COMMON_ARABIC_FIXES:
        t = re.sub(pattern, repl, t)
    return re.sub(r"\s+", " ", t).strip()

def transcribe_video(video_path, lang="ar", model_tier="medium", custom_prompt="", out_prefix=None):
    if out_prefix is None:
        out_prefix = os.path.join(BASE_DIR, "asr", "vs_whisper")
    wav_path = f"{out_prefix}.wav"
    json_path = f"{out_prefix}.json"
    for p in (wav_path, json_path):
        if os.path.exists(p):
            os.remove(p)

    # معالجة صوتية لتفكيك الكلام السريع وتوضيح مخارج الحروف
    audio_filters = (
        "highpass=f=100,"
        "equalizer=f=180:t=q:w=1.2:g=-3,"
        "equalizer=f=3200:t=q:w=1.5:g=4.5,"
        "lowpass=f=7800,"
        "acompressor=threshold=-20dB:ratio=3:attack=8:release=100,"
        "dynaudnorm=f=120:g=15"
    )
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-af", audio_filters,
        wav_path
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    model_path = get_best_model(model_tier)
    click.secho(f"[ASR] Using Model: {os.path.basename(model_path)}", fg="cyan", bold=True)

    base_prompt = (
        "تفريغ صوتي دقيق باللغة العربية الفصحى واللهجات العامية والمصطلحات التقنية، "
        "مع فصل الكلمات بشكل صحيح وإملاء سليم."
    )
    full_prompt = f"{base_prompt} {custom_prompt}".strip()

    cmd = [
        WHISPER_BIN,
        "-m", model_path,
        "-f", wav_path,
        "-l", lang,
        "-t", "4",
        "--beam-size", "5",
        "--best-of", "5",
        "--entropy-thold", "2.3",
        "--max-len", "16", "--split-on-word",
        "--prompt", full_prompt,
        "-oj",
        "-of", out_prefix
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not os.path.exists(json_path):
        raise RuntimeError(f"Whisper ASR failed:\n{res.stderr.decode('utf-8', errors='ignore')[-600:]}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    detected_lang = data.get("result", {}).get("language", lang)
    chunks = []
    for seg in data.get("transcription", []):
        raw_text = normalize_and_proofread_arabic(seg.get("text", ""))
        if not raw_text or (raw_text.startswith("[") and raw_text.endswith("]")):
            continue
        off = seg.get("offsets", {})
        st_s = off.get("from", 0) / 1000.0
        en_s = off.get("to", 0) / 1000.0
        words = raw_text.split()
        if not words:
            continue

        # 3 كلمات كحد أقصى في السطر الواحد لمقاومة الكلام السريع ومنع التزاحم
        max_w = 3
        sub_lines = [words[i:i + max_w] for i in range(0, len(words), max_w)]
        total_chars = max(1, sum(len(" ".join(sl)) for sl in sub_lines))
        cur_t = st_s
        for sl in sub_lines:
            line_str = " ".join(sl)
            frac = len(line_str) / total_chars
            dur = max(0.40, (en_s - st_s) * frac)
            chunks.append({
                "start": round(cur_t, 3),
                "end": round(cur_t + dur, 3),
                "text": line_str
            })
            cur_t += dur

    # منع تداخل الأزمنة بين السطور المتتالية في الكلام السريع
    for i in range(len(chunks) - 1):
        if chunks[i]["end"] > chunks[i + 1]["start"]:
            chunks[i]["end"] = round(max(chunks[i]["start"] + 0.25, chunks[i + 1]["start"] - 0.02), 3)

    return chunks, detected_lang

def _isolate_bidi_token(token: str, line_is_rtl: bool, use_isolates: bool = True) -> str:
    """Wrap LTR English/numeric tokens inside Arabic RTL lines while keeping punctuation RTL."""
    safe = token.replace("{", "(").replace("}", ")")
    if not line_is_rtl:
        return safe
    RLM = "\u200F"
    LRM = "\u200E"
    LRI = "\u2066"
    PDI = "\u2069"
    # Detect pure Arabic token vs mixed/LTR token (e.g., 90fps!, DRAA-AI, v2.0)
    has_ar = bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", safe))
    has_ltr = bool(re.search(r"[A-Za-z0-9]", safe))
    if has_ar or not has_ltr:
        return f"{RLM}{safe}{RLM}"
    m = re.match(r"^([^\w\u0600-\u06FF$#+]*)([\s\S]*?)([^\w\u0600-\u06FF%]+)$", safe)
    if m:
        lead, core, trail = m.groups()
    else:
        lead, core, trail = "", safe, ""
    if not core:
        return f"{RLM}{safe}{RLM}"
    if use_isolates:
        return f"{RLM}{lead}{LRI}{core}{PDI}{trail}{RLM}"
    return f"{RLM}{lead}{LRM}{core}{LRM}{trail}{RLM}"


_DANGLING_AR = {
    "في", "من", "على", "إلى", "الى", "عن", "مع", "بدون", "بلا", "دون", "غير",
    "لا", "ما", "لم", "لن", "أن", "ان", "إن", "او", "أو", "ثم", "بل", "لكن",
    "حتى", "عند", "بين", "كل", "بعض", "هذا", "هذه", "ذلك", "تلك", "الذي",
    "التي", "الذين", "يا", "قد", "هل", "إذا", "اذا", "لو", "لأن", "لان",
    "كما", "بعد", "قبل", "فوق", "تحت", "أمام", "خلف", "ضد", "نحو", "مثل",
}


def _is_dangling_ar(word: str) -> bool:
    if re.search(r"[.!?؟،؛:]$", word or ""):
        return False
    cleaned = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]", "", word or "")
    cleaned = re.sub(r"^[^\w\u0600-\u06FF]+|[^\w\u0600-\u06FF]+$", "", cleaned)
    return bool(cleaned) and (cleaned in _DANGLING_AR)


def _split_timed_phrases(timed_words: list[dict], max_words: int = 5, max_chars: int = 30) -> list[list[dict]]:
    """Split long Whisper segments into punchy Reels phrases without stranding Arabic particles."""
    if not timed_words:
        return []
    phrases: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0
    for i, w in enumerate(timed_words):
        wt = w["word"]
        gap = (float(w["start"]) - float(timed_words[i - 1]["end"])) if i > 0 else 0.0
        hard_pause = bool(cur) and gap >= 0.45
        size_break = bool(cur) and (len(cur) >= max_words or cur_chars + len(wt) > max_chars)
        if hard_pause or size_break:
            carry: list[dict] = []
            if size_break and not hard_pause:
                while len(cur) > 2 and _is_dangling_ar(cur[-1]["word"]):
                    carry.insert(0, cur.pop())
            phrases.append(cur)
            cur = carry
            cur_chars = sum(len(x["word"]) + 1 for x in cur)
        cur.append(w)
        cur_chars += len(wt) + 1
        if len(cur) >= 2 and re.search(r"[.!?؟،؛:]$", wt):
            phrases.append(cur)
            cur = []
            cur_chars = 0
    if cur:
        if len(cur) == 1 and phrases and len(phrases[-1]) <= max_words:
            phrases[-1].extend(cur)
        else:
            phrases.append(cur)
    return phrases


def build_ass_subtitle(
    chunks,
    ass_path,
    font_family="Tajawal",
    font_size=64,
    margin_v=760,
    accent_hex="&H0038D2FF&",
    max_words_per_line=5,
):
    """Generate BiDi-Native ASS subtitles with real word timestamps and RTL-safe per-word color sweep."""
    from transcript_adapter import align_text_to_words

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ViralCap,{font_family},{font_size},&H00FFFFFF,&H00FFFFFF,&H00120C08,&H65160E0A,-1,0,0,0,100,100,0,0,3,14,0,2,50,50,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    acc = str(accent_hex).strip()
    if not acc.endswith("&"):
        acc += "&"
    HIGHLIGHT = r"{\1c" + acc + "}"
    WHITE = r"{\1c&H00FFFFFF&}"
    RLM = "\u200F"
    use_isolates = os.environ.get("BIDI_ISOLATES", "1") != "0"
    lines = [header]

    for ch in chunks:
        txt = normalize_and_proofread_arabic(ch.get("text", ""))
        if not txt.strip():
            continue
        ch_start = float(ch["start"])
        ch_end = max(ch_start + 0.15, float(ch["end"]))
        timed_words = align_text_to_words(txt, ch.get("words") or [], ch_start, ch_end)
        phrases = _split_timed_phrases(timed_words, max_words=max_words_per_line)

        for phrase in phrases:
            p_text = " ".join(w["word"] for w in phrase)
            rtl = is_arabic_text(p_text)
            prefix_dir = RLM if rtl else ""
            p_end = float(phrase[-1]["end"])
            for active_idx, cur_w in enumerate(phrase):
                st_t = float(cur_w["start"])
                en_t = float(phrase[active_idx + 1]["start"]) if active_idx + 1 < len(phrase) else p_end
                en_t = max(st_t + 0.04, en_t)
                seg_st = format_ass_time(st_t)
                seg_en = format_ass_time(en_t)

                styled_words = []
                for i, w in enumerate(phrase):
                    tok = _isolate_bidi_token(w["word"], rtl, use_isolates=use_isolates)
                    if i == active_idx:
                        styled_words.append(f"{HIGHLIGHT}{tok}{WHITE}")
                    else:
                        styled_words.append(f"{WHITE}{tok}")

                anim_tag = r"{\fscx95\fscy95\t(0,90,\fscx100\fscy100)}" if active_idx == 0 else ""
                lines.append(f"Dialogue: 0,{seg_st},{seg_en},ViralCap,,0,0,0,,{anim_tag}" + ("\u202B" if rtl else "") + prefix_dir + " ".join(styled_words) + ("\u202C" if rtl else ""))

    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")


@click.command()
@click.option("--input", "-i", "input_video", required=True)
@click.option("--output", "-o", "output_video", required=True)
@click.option("--font", "-f", "font_name", type=click.Choice(["cairo", "tajawal", "changa", "montserrat", "naskh"]), default="tajawal", show_default=True)
@click.option("--size", default=64, show_default=True)
@click.option("--lang", default="ar", show_default=True)
@click.option("--model", "model_tier", type=click.Choice(["medium", "small"]), default="medium", show_default=True)
@click.option("--prompt", "custom_prompt", default="")
@click.option("--from-json", "from_json", default=None)
@click.option("--accent", type=click.Choice(["gold", "cyan"]), default="gold", show_default=True)
@click.option("--transcribe-only", is_flag=True)
def main(input_video, output_video, font_name, size, lang, model_tier, custom_prompt, from_json, accent, transcribe_only):
    """محرك الترجمة الحركية عالي الدقة والمحصن ضد الكلام السريع"""
    input_video = os.path.expanduser(input_video)
    output_video = os.path.expanduser(output_video)
    os.makedirs(os.path.dirname(output_video), exist_ok=True)

    t0 = time.perf_counter()
    transcript_out = os.path.splitext(output_video)[0] + "_transcript.json"
    ass_out = os.path.splitext(output_video)[0] + ".ass"

    if from_json and os.path.exists(os.path.expanduser(from_json)):
        from transcript_adapter import load_canonical_transcript
        saved = load_canonical_transcript(from_json)
        chunks = saved["chunks"]
        det_lang = saved.get("language", lang)
        click.echo(f"Loaded canonical transcript ({saved.get('source_format')}) from {from_json}")
    else:
        click.echo("1/2 Transcribing Speech with Fast-Speech Anti-Collision...")
        chunks, det_lang = transcribe_video(input_video, lang=lang, model_tier=model_tier, custom_prompt=custom_prompt)
        with open(transcript_out, "w", encoding="utf-8") as f:
            json.dump({"language": det_lang, "chunks": chunks}, f, ensure_ascii=False, indent=2)
        click.secho(f"Saved Transcript JSON -> {transcript_out}", fg="yellow")

    if transcribe_only:
        for idx_c, c in enumerate(chunks, 1):
            click.echo(f"  {idx_c:02d}. [{c['start']:.2f}s -> {c['end']:.2f}s] {c['text']}")
        return

    font_family = FONT_NAMES.get(font_name.lower(), "Tajawal")
    accent_hex = "&H00FFD238&" if accent == "cyan" else "&H0038D2FF&"
    build_ass_subtitle(chunks, ass_out, font_family=font_family, font_size=size, margin_v=760, accent_hex=accent_hex)
    click.echo(f"2/2 Rendering RTL-Locked Captions ({font_family}) via FFmpeg...")

    esc_ass = ass_out.replace("\\", "/").replace(":", "\\:")
    esc_fonts = FONTS_DIR.replace("\\", "/").replace(":", "\\:")
    vf = f"subtitles='{esc_ass}':fontsdir='{esc_fonts}',format=yuv420p"

    cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-vf", vf,
        "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
        "-preset", "fast", "-crf", "18",
        "-c:a", "copy", "-movflags", "+faststart",
        output_video
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg libass error:\n{res.stderr.decode('utf-8', errors='ignore')[-800:]}")

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(output_video) / (1024 * 1024)
    click.secho(f"\nDONE! Saved: {output_video} ({size_mb:.2f} MB) in {elapsed:.1f}s", fg="green", bold=True)

if __name__ == "__main__":
    main()
