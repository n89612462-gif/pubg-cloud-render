#!/usr/bin/env python3
import os
import re
import json
import math
import time
import wave
import subprocess
import click
import cv2
import numpy as np
import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm

BASE_DIR = os.path.expanduser("~/VideoStudio")
FONTS_DIR = os.path.join(BASE_DIR, "fonts")
SFX_DIR = os.path.join(BASE_DIR, "sfx")
BROLL_DIR = os.path.join(BASE_DIR, "assets", "broll")
CONFIG_PATH = os.path.join(BASE_DIR, "studio_config.json")

os.makedirs(SFX_DIR, exist_ok=True)
os.makedirs(BROLL_DIR, exist_ok=True)

def load_studio_config():
    defaults = {
        "video": {
            "show_progress_bar": True,
            "progress_bar_color": [56, 210, 255],
            "hook_duration_sec": 3.2
        },
        "captions": {
            "font_family": "Tajawal",
            "font_size": 64,
            "margin_v": 720,
            "primary_hex": "&H00FFFFFF",
            "highlight_hex": "&H0038D2FF"
        }
    }
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            for k, v in user_cfg.items():
                if isinstance(v, dict) and k in defaults:
                    defaults[k].update(v)
        except Exception:
            pass
    return defaults

def shape_ar_safe(text):
    try:
        from PIL import features
        if features.check("raqm"):
            return text
    except Exception:
        pass
    cfg = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False, "support_ligatures": True})
    return get_display(cfg.reshape(text))

def format_ass_time(seconds):
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def build_true_rtl_sweep_ass(chunks, ass_path, cfg):
    r"""
    Dual-Layer RTL \clip Sweep upgraded with:
    - Real word-level timing (transcript_adapter.align_text_to_words)
    - Reels phrase chunking + Arabic dangling-particle guard
    - BiDi isolation (LRI/PDI) for English/numeric tokens inside RTL Arabic
    - Dynamic \clip Y-band tied to margin_v and font_size (no hardcoded 950..1320)
    - Optional captions.mode == "word_pop" switching to per-word color highlight
    """
    from transcript_adapter import align_text_to_words
    from auto_captions_pro import (
        _isolate_bidi_token,
        _split_timed_phrases,
        build_ass_subtitle,
        is_arabic_text,
        normalize_and_proofread_arabic,
    )

    cap_cfg = cfg["captions"]
    font_family = cap_cfg.get("font_family", "Tajawal")
    font_size = int(cap_cfg.get("font_size", 64))
    margin_v = int(cap_cfg.get("margin_v", 720))
    primary_hex = str(cap_cfg.get("primary_hex", "&H00FFFFFF"))
    highlight_hex = str(cap_cfg.get("highlight_hex", "&H0038D2FF"))
    mode = str(cap_cfg.get("mode", "rtl_sweep")).strip().lower()
    max_words = int(cap_cfg.get("max_words_per_line", 5))

    if mode == "word_pop":
        build_ass_subtitle(
            chunks,
            ass_path,
            font_family=font_family,
            font_size=font_size,
            margin_v=margin_v,
            accent_hex=highlight_hex,
            max_words_per_line=max_words,
        )
        return

    y_bot = min(1920, max(120, 1920 - margin_v + 100))
    y_top = max(0, 1920 - margin_v - int(font_size * 3.8))
    use_isolates = os.environ.get("BIDI_ISOLATES", "1") != "0"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: BaseWhite,{font_family},{font_size},{primary_hex},{primary_hex},&H00120C08,&H80100C08,-1,0,0,0,100,100,0,0,3,16,0,2,50,50,{margin_v},1
Style: SweepGold,{font_family},{font_size},{highlight_hex},{highlight_hex},&H00120C08,&H00000000,-1,0,0,0,100,100,0,0,1,4,0,2,50,50,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    RLM = "\u200F"
    lines = [header]
    for ch in chunks:
        txt = normalize_and_proofread_arabic(str(ch.get("text", "")).strip())
        if not txt:
            continue
        ch_start = float(ch["start"])
        ch_end = max(ch_start + 0.15, float(ch["end"]))
        timed_words = align_text_to_words(txt, ch.get("words") or [], ch_start, ch_end)
        phrases = _split_timed_phrases(timed_words, max_words=max_words)

        for phrase in phrases:
            p_raw = " ".join(w["word"] for w in phrase).strip()
            if not p_raw:
                continue
            rtl = is_arabic_text(p_raw)
            prefix_dir = RLM if rtl else ""
            rendered = " ".join(
                _isolate_bidi_token(w["word"], rtl, use_isolates=use_isolates)
                for w in phrase
            )
            st_f = float(phrase[0]["start"])
            en_f = max(st_f + 0.14, float(phrase[-1]["end"]))
            dur_ms = max(120, int((en_f - st_f) * 1000))
            st = format_ass_time(st_f)
            en = format_ass_time(en_f)

            pop = r"{\fscx92\fscy92\t(0,95,\fscx102\fscy102)\t(95,160,\fscx100\fscy100)}"
            lines.append(f"Dialogue: 0,{st},{en},BaseWhite,,0,0,0,,{pop}{prefix_dir}{rendered}")
            if rtl:
                sweep = f"{{\\clip(1040,{y_top},1040,{y_bot})\\t(0,{dur_ms},\\clip(40,{y_top},1040,{y_bot}))}}"
            else:
                sweep = f"{{\\clip(40,{y_top},40,{y_bot})\\t(0,{dur_ms},\\clip(40,{y_top},1040,{y_bot}))}}"
            lines.append(f"Dialogue: 1,{st},{en},SweepGold,,0,0,0,,{pop}{sweep}{prefix_dir}{rendered}")

    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")


def generate_layered_transition_sfx(path, dur=0.35, sr=44100):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(99)
    noise = rng.normal(0, 1, n)
    env_w = np.sin(np.pi * (t / dur)) ** 1.6
    whoosh = np.zeros(n, dtype=np.float32)
    prev = 0.0
    for i in range(n):
        alpha = 0.04 + 0.25 * math.sin(math.pi * (t[i] / dur))
        prev = prev + alpha * (noise[i] - prev)
        whoosh[i] = prev * env_w[i]

    t_sub = np.maximum(0.0, t - 0.10)
    sub_freq = 115.0 * np.exp(-t_sub * 14.0) + 45.0
    sub_phase = 2.0 * np.pi * np.cumsum(sub_freq) / sr
    sub = np.sin(sub_phase) * np.exp(-t_sub * 18.0) * (t >= 0.10)
    chime = (np.sin(2 * np.pi * 1318.5 * t_sub) * 0.5 + np.sin(2 * np.pi * 1975.5 * t_sub) * 0.3) * np.exp(-t_sub * 22.0) * (t >= 0.12)

    mix = whoosh * 0.55 + sub * 0.65 + chime * 0.25
    mix = mix / (np.max(np.abs(mix)) + 1e-6) * 0.72
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

def extract_hook_title(chunks):
    """استخراج عنوان خطاف جذاب من أول 1-2 جملة في الفيديو"""
    if not chunks:
        return ""
    words = []
    for ch in chunks[:2]:
        words.extend(ch["text"].strip().split())
        if len(words) >= 6:
            break
    hook_words = words[:7]
    title = " ".join(hook_words)
    if len(words) > 7 and not title.endswith(("؟", "!", ".")):
        title += "..."
    return title

def extract_context_events(chunks, hook_end_sec=3.2):
    hud_events = []
    split_events = []
    num_words = {
        "واحد": "1", "اثنين": "2", "ثلاثة": "3", "أربعة": "4", "خمسة": "5",
        "عشرة": "10", "عشرين": "20", "ثلاثين": "30", "خمسين": "50",
        "مية": "100%", "مئة": "100%", "ألف": "1,000+", "مليون": "1M+"
    }

    # نبدأ البطاقات الجانبية بعد انتهاء خطاف البداية لتجنب التداخل البصري
    last_event_t = max(0.0, hook_end_sec - 1.5)
    for idx, ch in enumerate(chunks):
        txt = ch["text"].strip()
        st = float(ch["start"])
        if st < hook_end_sec + 0.5 or st - last_event_t < 5.5 or len(txt.split()) < 2:
            continue

        digit_match = re.search(r"(\d+%?)", txt)
        found_num = digit_match.group(1) if digit_match else None
        if not found_num:
            for nw, val in num_words.items():
                if nw in txt:
                    found_num = val
                    break

        if found_num and len(split_events) < 2:
            short_quote = " ".join(txt.split()[:4])
            split_events.append({
                "start": st,
                "end": st + 1.9,
                "big_num": found_num,
                "ar": short_quote,
                "en": "KEY METRIC HIGHLIGHT",
                "col": (56, 210, 255)
            })
            last_event_t = st
            continue

        if len(hud_events) < 3 and len(txt.split()) >= 3:
            short_title = " ".join(txt.split()[:4])
            palette = [(255, 200, 45), (0, 225, 255), (65, 240, 165)]
            tags = ["KEY TAKEAWAY", "PRO INSIGHT", "CORE CONCEPT"]
            icons = ["alert", "chip", "star"]
            c_idx = len(hud_events) % 3
            hud_events.append({
                "start": st,
                "end": st + 2.1,
                "icon": icons[c_idx],
                "en": tags[c_idx],
                "ar": short_title,
                "col": palette[c_idx]
            })
            last_event_t = st

    return hud_events, split_events

def load_broll_library():
    lib = []
    if not os.path.exists(BROLL_DIR):
        return lib
    for fname in sorted(os.listdir(BROLL_DIR)):
        if fname.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
            fpath = os.path.join(BROLL_DIR, fname)
            clean_name = os.path.splitext(fname)[0].replace("-", "_").replace(" ", "_")
            keywords = [w.strip().lower() for w in clean_name.split("_") if len(w.strip()) >= 2]
            lib.append({"path": fpath, "name": fname, "keywords": keywords})
    return lib

def plan_manifest_broll_overlays(manifest_path, chunks, hook_end_sec=3.2, min_gap_sec=3.0):
    """Build B-Roll overlays strictly from a per-run manifest linked to post-cut cues."""
    if not manifest_path or not os.path.exists(manifest_path):
        return []
    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            clips = json.load(mf).get("clips", [])
    except Exception:
        return []
    if not clips:
        return []

    by_id = {int(c.get("id", i)): c for i, c in enumerate(chunks)}
    candidates = []
    for clip in clips:
        fpath = clip.get("file", "")
        if not fpath or not os.path.exists(fpath) or os.path.getsize(fpath) < 30_000:
            continue
        sid = clip.get("segment_id")
        st = None
        if sid is not None:
            try:
                sid_i = int(sid)
                if sid_i in by_id:
                    st = float(by_id[sid_i]["start"])
            except (TypeError, ValueError):
                pass
        if st is None and clip.get("start") is not None:
            st = float(clip["start"])
        if st is None or st < hook_end_sec + 0.3:
            continue
        candidates.append((st, fpath))

    candidates.sort(key=lambda item: item[0])

    overlays = []
    used_files = set()
    last_end = None
    for st, fpath in candidates:
        if fpath in used_files:
            continue
        if last_end is not None and st - last_end < min_gap_sec:
            continue
        dur = 2.6
        overlays.append({
            "start": round(st, 3),
            "end": round(st + dur, 3),
            "path": fpath,
            "name": os.path.splitext(os.path.basename(fpath))[0],
            "mode": "fullscreen" if len(overlays) % 2 == 0 else "split",
        })
        used_files.add(fpath)
        last_end = st + dur
    return overlays


def plan_real_broll_overlays(chunks, broll_lib, hook_end_sec=3.2):
    if not broll_lib:
        return []
    overlays = []
    used_files = set()
    last_end = None

    for ch in chunks:
        txt = ch["text"].strip().lower()
        st = float(ch["start"])
        if st < hook_end_sec + 0.3 or (last_end is not None and st - last_end < 3.5):
            continue

        best_match = None
        for item in broll_lib:
            if item["path"] in used_files:
                continue
            if any(kw in txt for kw in item["keywords"]):
                best_match = item
                break

        if best_match:
            dur = 2.6
            overlays.append({
                "start": st,
                "end": st + dur,
                "path": best_match["path"],
                "name": best_match["name"],
                "mode": "fullscreen" if len(overlays) % 2 == 0 else "split"
            })
            used_files.add(best_match["path"])
            last_end = st + dur
    return overlays

class BrollPlayer:
    def __init__(self, overlays, W, H, fps):
        self.overlays = overlays
        self.W = W
        self.H = H
        self.fps = fps
        self.caps = {}
        for ov in overlays:
            self.caps[ov["path"]] = cv2.VideoCapture(ov["path"])

    def apply(self, frame_bgr, t_sec):
        for ov in self.overlays:
            if ov["start"] <= t_sec <= ov["end"]:
                cap = self.caps.get(ov["path"])
                if not cap:
                    return frame_bgr
                ret, b_frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, b_frame = cap.read()
                if not ret:
                    return frame_bgr

                prog = (t_sec - ov["start"]) / max(0.01, ov["end"] - ov["start"])
                if prog < 0.12:
                    alpha = prog / 0.12
                elif prog > 0.88:
                    alpha = (1.0 - prog) / 0.12
                else:
                    alpha = 1.0

                zoom = 1.0 + 0.08 * prog
                bh, bw = b_frame.shape[:2]

                if ov["mode"] == "fullscreen":
                    target_w, target_h = self.W, self.H
                else:
                    target_w, target_h = self.W, int(self.H * 0.46)

                scale = max(target_w / bw, target_h / bh) * zoom
                nw, nh = int(bw * scale), int(bh * scale)
                resized = cv2.resize(b_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                ox = max(0, (nw - target_w) // 2)
                oy = max(0, (nh - target_h) // 2)
                cropped = resized[oy:oy + target_h, ox:ox + target_w]
                cropped = cv2.convertScaleAbs(cropped, alpha=1.06, beta=-6)

                out = frame_bgr.copy()
                if ov["mode"] == "fullscreen":
                    out = cv2.addWeighted(cropped, alpha, out, 1.0 - alpha, 0)
                else:
                    sh = int(target_h * alpha)
                    if sh > 10:
                        shift_y = int(sh * 0.45)
                        out[shift_y:, :] = frame_bgr[:self.H - shift_y, :]
                        out[:sh, :] = cropped[:sh, :]
                        cv2.line(out, (0, sh), (self.W, sh), (56, 210, 255), 5)
                return out
        return frame_bgr

    def release(self):
        for c in self.caps.values():
            c.release()

def apply_viral_hook_banner(frame_bgr, progress, hook_text):
    """رسم خطاف البداية السينمائي في أول 3.2 ثوانٍ بتأثير زجاجي متوهج"""
    if not hook_text:
        return frame_bgr

    H, W = frame_bgr.shape[:2]
    # حركة دخول زنبركية ناعمة وخروج سلس
    if progress < 0.16:
        p = progress / 0.16
        c1 = 1.70158
        c3 = c1 + 1
        ease = 1 + c3 * ((p - 1) ** 3) + c1 * ((p - 1) ** 2)
        alpha = min(1.0, p * 1.4)
    elif progress > 0.84:
        p = (1.0 - progress) / 0.16
        ease = max(0.0, p)
        alpha = max(0.0, p)
    else:
        ease = 1.0
        alpha = 1.0

    box_w, box_h = 940, 175
    x0 = (W - box_w) // 2
    y0 = 145 - int((1.0 - ease) * 45)
    x1, y1 = x0 + box_w, y0 + box_h

    # طمس الخلفية خلف البطاقة الزجاجية (Frosted Glass Effect)
    y0_c, y1_c = max(0, y0), min(H, y1)
    x0_c, x1_c = max(0, x0), min(W, x1)
    if y1_c > y0_c + 10 and x1_c > x0_c + 10:
        roi = frame_bgr[y0_c:y1_c, x0_c:x1_c]
        blurred_roi = cv2.GaussianBlur(roi, (35, 35), 0)
        frame_bgr[y0_c:y1_c, x0_c:x1_c] = cv2.addWeighted(blurred_roi, 0.75 * alpha, roi, 1.0 - 0.75 * alpha, 0)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    gold_rgb = (255, 210, 56)
    fill_alpha = int(218 * alpha)
    border_alpha = int(245 * alpha)

    # جسم البطاقة الزجاجية
    draw.rounded_rectangle([x0, y0, x1, y1], radius=30, fill=(10, 13, 22, fill_alpha), outline=(*gold_rgb, border_alpha), width=3)
    # لمعة زجاجية علوية (Specular Highlight)
    draw.rounded_rectangle([x0 + 35, y0 + 4, x1 - 35, y0 + 9], radius=3, fill=(255, 255, 255, int(95 * alpha)))

    # شارة علوية صغيرة (FEATURED TOPIC)
    badge_w, badge_h = 220, 32
    bx0 = (W - badge_w) // 2
    by0 = y0 - 16
    draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], radius=16, fill=(*gold_rgb, border_alpha))
    f_badge = ImageFont.truetype(os.path.join(FONTS_DIR, "Montserrat.ttf"), 17)
    bb_b = draw.textbbox((0, 0), "WATCH THIS FIRST", font=f_badge)
    draw.text(((W - (bb_b[2] - bb_b[0])) // 2, by0 + 6), "WATCH THIS FIRST", font=f_badge, fill=(12, 14, 20, border_alpha))

    # نص الخطاف العربي بخط عريض وواضح
    f_hook = ImageFont.truetype(os.path.join(FONTS_DIR, "Cairo.ttf"), 46)
    ar_vis = shape_ar_safe(hook_text)
    bb_h = draw.textbbox((0, 0), ar_vis, font=f_hook)
    tx = (W - (bb_h[2] - bb_h[0])) // 2
    ty = y0 + (box_h - (bb_h[3] - bb_h[1])) // 2 - 6
    draw.text((tx + 2, ty + 3), ar_vis, font=f_hook, fill=(0, 0, 0, int(180 * alpha)))
    draw.text((tx, ty), ar_vis, font=f_hook, fill=(255, 255, 255, border_alpha))

    # شريط عد تنازلي سفلي داخل بطاقة الخطاف
    bar_x0, bar_x1 = x0 + 40, x1 - 40
    bar_y = y1 - 14
    draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 5], radius=3, fill=(255, 255, 255, int(40 * alpha)))
    rem_w = int((bar_x1 - bar_x0) * max(0.0, 1.0 - progress))
    draw.rounded_rectangle([bar_x1 - rem_w, bar_y, bar_x1, bar_y + 5], radius=3, fill=(*gold_rgb, border_alpha))

    ov_np = np.array(overlay)
    al = ov_np[:, :, 3:4].astype(np.float32) / 255.0
    ov_bgr = cv2.cvtColor(ov_np[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    np.multiply(frame_bgr, (1.0 - al), out=ov_bgr, casting='unsafe')
    return np.clip(ov_bgr + cv2.cvtColor(ov_np[:, :, :3], cv2.COLOR_RGB2BGR) * al, 0, 255).astype(np.uint8)

def apply_luxury_glass_hud_card(frame_bgr, progress, icon_type, en_tag, ar_title, accent_rgb):
    """تصميم بطاقة HUD زجاجية فاخرة مع طمس الخلفية ولمعة حواف"""
    H, W = frame_bgr.shape[:2]
    if progress < 0.18:
        p = progress / 0.18
        c1 = 1.70158
        c3 = c1 + 1
        ease = 1 + c3 * ((p - 1) ** 3) + c1 * ((p - 1) ** 2)
        alpha_mult = min(1.0, p * 1.5)
    elif progress > 0.85:
        p = (1.0 - progress) / 0.15
        ease = max(0.0, p)
        alpha_mult = max(0.0, p)
    else:
        ease = 1.0
        alpha_mult = 1.0

    cw, ch = 500, 152
    target_x = W - cw - 36 + int((1.0 - ease) * 80)
    target_y = 310 + int(6 * math.sin(progress * math.pi * 2))

    # تطبيق طمس زجاجي على منطقة البطاقة في الإطار الأصلي
    x0_c, y0_c = max(0, target_x), max(0, target_y)
    x1_c, y1_c = min(W, target_x + cw), min(H, target_y + ch)
    if x1_c > x0_c + 10 and y1_c > y0_c + 10:
        roi = frame_bgr[y0_c:y1_c, x0_c:x1_c]
        blurred = cv2.GaussianBlur(roi, (29, 29), 0)
        frame_bgr[y0_c:y1_c, x0_c:x1_c] = cv2.addWeighted(blurred, 0.72 * alpha_mult, roi, 1.0 - 0.72 * alpha_mult, 0)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)

    x0, y0, x1, y1 = 20, 20, 20 + cw, 20 + ch
    # خلفية زجاجية داكنة فاخرة شبه شفافة (Alpha 195 بدلاً من 234 لإظهار الطمس الزجاجي)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=28, fill=(10, 14, 24, 195), outline=(*accent_rgb, 235), width=3)
    # إطار داخلي رفيع أبيض شفاف يعطي عمق زجاجي (Inner Rim Light)
    draw.rounded_rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], radius=24, outline=(255, 255, 255, 45), width=1)
    # لمعة علوية
    draw.rounded_rectangle([x0 + 28, y0 + 3, x1 - 28, y0 + 8], radius=3, fill=(255, 255, 255, 110))

    bar_x0, bar_x1 = x0 + 26, x1 - 26
    bar_y = y1 - 14
    draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 5], radius=3, fill=(255, 255, 255, 40))
    fill_w = int((bar_x1 - bar_x0) * min(1.0, max(0.05, progress)))
    draw.rounded_rectangle([bar_x1 - fill_w, bar_y, bar_x1, bar_y + 5], radius=3, fill=(*accent_rgb, 255))

    pulse = 1.0 + 0.06 * math.sin(progress * math.pi * 6)
    r = int(42 * pulse)
    ic_x, ic_y = x1 - 68, (y0 + y1) // 2 - 4
    draw.ellipse([ic_x - r, ic_y - r, ic_x + r, ic_y + r], fill=(*accent_rgb, 55), outline=(*accent_rgb, 245), width=3)

    if icon_type == "alert":
        pts = [(ic_x, ic_y - 20), (ic_x - 19, ic_y + 15), (ic_x + 19, ic_y + 15)]
        draw.polygon(pts, outline=accent_rgb, width=4)
        draw.line([(ic_x, ic_y - 7), (ic_x, ic_y + 3)], fill=(255, 255, 255, 255), width=4)
        draw.ellipse([ic_x - 2, ic_y + 7, ic_x + 2, ic_y + 12], fill=(255, 255, 255, 255))
    elif icon_type == "chip":
        draw.rounded_rectangle([ic_x - 15, ic_y - 15, ic_x + 15, ic_y + 15], radius=5, outline=accent_rgb, width=4)
        draw.rectangle([ic_x - 5, ic_y - 5, ic_x + 5, ic_y + 5], fill=(255, 255, 255, 245))
    else:
        pts = [
            (ic_x, ic_y - 21), (ic_x + 6, ic_y - 6), (ic_x + 21, ic_y),
            (ic_x + 6, ic_y + 6), (ic_x, ic_y + 21), (ic_x - 6, ic_y + 6),
            (ic_x - 21, ic_y), (ic_x - 6, ic_y - 6)
        ]
        draw.polygon(pts, fill=accent_rgb, outline=(255, 255, 255, 240))

    f_en = ImageFont.truetype(os.path.join(FONTS_DIR, "Montserrat.ttf"), 18)
    f_ar = ImageFont.truetype(os.path.join(FONTS_DIR, "Tajawal-Bold.ttf"), 34)
    ar_vis = shape_ar_safe(ar_title)
    bb_en = draw.textbbox((0, 0), en_tag, font=f_en)
    bb_ar = draw.textbbox((0, 0), ar_vis, font=f_ar)
    tr_x = ic_x - r - 20
    draw.text((tr_x - (bb_en[2] - bb_en[0]), y0 + 20), en_tag, font=f_en, fill=(*accent_rgb, 250))
    draw.text((tr_x - (bb_ar[2] - bb_ar[0]), y0 + 50), ar_vis, font=f_ar, fill=(255, 255, 255, 255))

    new_w = max(10, int(card.width * (0.78 + 0.22 * ease)))
    new_h = max(10, int(card.height * (0.78 + 0.22 * ease)))
    card_scaled = card.resize((new_w, new_h), Image.Resampling.BILINEAR)
    if alpha_mult < 0.99:
        r_c, g_c, b_c, a_c = card_scaled.split()
        a_c = a_c.point(lambda v: int(v * alpha_mult))
        card_scaled = Image.merge("RGBA", (r_c, g_c, b_c, a_c))

    overlay.paste(card_scaled, (max(0, target_x - 20), max(0, target_y - 20)), card_scaled)
    ov_np = np.array(overlay)
    al = ov_np[:, :, 3:4].astype(np.float32) / 255.0
    ov_bgr = cv2.cvtColor(ov_np[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    np.multiply(frame_bgr, (1.0 - al), out=ov_bgr, casting='unsafe')
    return np.clip(ov_bgr + cv2.cvtColor(ov_np[:, :, :3], cv2.COLOR_RGB2BGR) * al, 0, 255).astype(np.uint8)

def draw_top_progress_bar(frame_bgr, global_progress, bar_color_bgr=(56, 210, 255)):
    """رسم شريط تقدم علوي ذهبي نحيف مع رأس مضيء لزيادة نسبة إكمال الفيديو"""
    H, W = frame_bgr.shape[:2]
    bar_h = 9
    # خلفية داكنة شبه شفافة للشريط
    frame_bgr[:bar_h, :] = (frame_bgr[:bar_h, :].astype(np.float32) * 0.35).astype(np.uint8)

    fill_w = int(W * min(1.0, max(0.0, global_progress)))
    if fill_w > 0:
        frame_bgr[:bar_h, :fill_w] = bar_color_bgr
        # رأس مضيء أبيض في نهاية الشريط (Glowing Tip)
        tip_x0 = max(0, fill_w - 18)
        frame_bgr[:bar_h + 2, tip_x0:fill_w] = (230, 250, 255)
    return frame_bgr

def draw_split_screen_broll(frame_bgr, progress, big_num, title_ar, subtitle_en, accent_rgb):
    H, W = frame_bgr.shape[:2]
    if progress < 0.15:
        t_in = progress / 0.15
        split_ratio = 0.44 * (1 - (1 - t_in) ** 3)
    elif progress > 0.85:
        t_out = (1.0 - progress) / 0.15
        split_ratio = 0.44 * (1 - (1 - t_out) ** 3)
    else:
        split_ratio = 0.44

    split_h = int(H * split_ratio)
    if split_h < 20:
        return frame_bgr

    out = frame_bgr.copy()
    shift_y = int(split_h * 0.55)
    out[shift_y:, :] = frame_bgr[:H - shift_y, :]

    panel = Image.new("RGBA", (W, split_h), (8, 12, 22, 255))
    draw = ImageDraw.Draw(panel)

    grid_step = 60
    offset_g = int((progress * 180) % grid_step)
    for gx in range(0, W, grid_step):
        draw.line([(gx, 0), (gx, split_h)], fill=(*accent_rgb, 28), width=1)
    for gy in range(offset_g, split_h, grid_step):
        draw.line([(0, gy), (W, gy)], fill=(*accent_rgb, 28), width=1)

    cx, cy = W // 2, split_h // 2
    for k in range(3):
        rad = int(((progress * 2.5 + k * 0.33) % 1.0) * 260) + 30
        al = max(0, int(140 * (1.0 - rad / 300.0)))
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(*accent_rgb, al), width=3)

    f_num = ImageFont.truetype(os.path.join(FONTS_DIR, "Montserrat.ttf"), 115)
    f_big = ImageFont.truetype(os.path.join(FONTS_DIR, "Cairo.ttf"), 48)
    ar_vis = shape_ar_safe(title_ar)
    bb_n = draw.textbbox((0, 0), big_num, font=f_num)
    bb_a = draw.textbbox((0, 0), ar_vis, font=f_big)

    draw.text(((W - (bb_n[2] - bb_n[0])) // 2, cy - 95), big_num, font=f_num, fill=(*accent_rgb, 255))
    draw.text(((W - (bb_a[2] - bb_a[0])) // 2, cy + 35), ar_vis, font=f_big, fill=(255, 255, 255, 255))
    draw.rectangle([0, split_h - 6, W, split_h], fill=(*accent_rgb, 255))

    panel_bgr = cv2.cvtColor(np.array(panel)[:, :, :3], cv2.COLOR_RGB2BGR)
    out[:split_h, :] = panel_bgr
    return out

@click.command()
@click.option("--input", "-i", "input_video", required=True)
@click.option("--transcript", "-t", "transcript_json", required=True)
@click.option("--output", "-o", "output_video", required=True)
@click.option("--plan", "-p", "plan_path", default=None, help="Optional ai_director_plan.json")
@click.option("--broll-manifest", "-m", "broll_manifest", default=None, help="Optional per-video B-Roll manifest JSON")
def main(input_video, transcript_json, output_video, plan_path, broll_manifest):
    input_video = os.path.expanduser(input_video)
    transcript_json = os.path.expanduser(transcript_json)
    output_video = os.path.expanduser(output_video)
    os.makedirs(os.path.dirname(output_video), exist_ok=True)

    cfg = load_studio_config()
    hook_dur = float(cfg["video"].get("hook_duration_sec", 3.2))
    show_bar = bool(cfg["video"].get("show_progress_bar", True))
    bar_bgr = tuple(cfg["video"].get("progress_bar_color", [56, 210, 255]))

    t0 = time.perf_counter()
    from transcript_adapter import load_canonical_transcript
    chunks = load_canonical_transcript(transcript_json).get("chunks", [])

    ai_plan_path = os.path.expanduser(plan_path) if plan_path else os.path.join(BASE_DIR, "output", "ai_director_plan.json")
    ai_plan = {}
    if os.path.exists(ai_plan_path):
        try:
            with open(ai_plan_path, "r", encoding="utf-8") as f_ai:
                ai_plan = json.load(f_ai)
        except Exception:
            ai_plan = {}
    hook_title = ai_plan.get("hook_title", "").strip() or extract_hook_title(chunks)
    manifest_p = os.path.expanduser(broll_manifest) if broll_manifest else None
    broll_overlays = plan_manifest_broll_overlays(manifest_p, chunks, hook_end_sec=hook_dur)
    if broll_overlays:
        click.secho(f"[AI B-Roll Manifest] Loaded {len(broll_overlays)} cue-matched clip(s)!", fg="green", bold=True)
    else:
        broll_lib = load_broll_library()
        broll_overlays = plan_real_broll_overlays(chunks, broll_lib, hook_end_sec=hook_dur)
        if broll_overlays:
            click.secho(f"[Real B-Roll Fallback] Matched {len(broll_overlays)} clip(s) from assets/broll!", fg="green", bold=True)

    hud_events, split_events = extract_context_events(chunks, hook_end_sec=hook_dur)
    if ai_plan.get("hud_cards"):
        ai_huds = []
        palette = [(255, 200, 45), (0, 225, 255), (65, 240, 165)]
        icons = ["alert", "chip", "star"]
        for i_c, card in enumerate(ai_plan["hud_cards"][:3]):
            seg_id = int(card.get("segment_id", -1))
            if 0 <= seg_id < len(chunks):
                st_c = float(chunks[seg_id]["start"])
                if st_c >= hook_dur + 0.3:
                    ai_huds.append({
                        "start": st_c,
                        "end": st_c + 2.2,
                        "icon": icons[i_c % 3],
                        "en": card.get("en_tag", "AI INSIGHT")[:22].upper(),
                        "ar": card.get("ar_title", "")[:32],
                        "col": palette[i_c % 3]
                    })
        if ai_huds:
            hud_events = ai_huds
    if broll_overlays:
        split_events = [sp for sp in split_events if not any(abs(sp["start"] - ov["start"]) < 3.0 for ov in broll_overlays)]
    click.secho(f"[Studio V20 PRO] Hook Banner ({hook_dur}s) + {len(hud_events)} Glass HUD Cards + {len(split_events)} Split Scenes", fg="cyan", bold=True)

    ass_path = os.path.splitext(output_video)[0] + "_rtl_sweep.ass"
    build_true_rtl_sweep_ass(chunks, ass_path, cfg)

    all_sfx_times = sorted([0.05] + [e["start"] for e in hud_events] + [e["start"] for e in split_events] + [e["start"] for e in broll_overlays])
    sfx_wav = os.path.join(SFX_DIR, "studio_transition.wav")
    generate_layered_transition_sfx(sfx_wav, sr=48000)

    tmp_audio_vid = os.path.join(os.path.dirname(output_video), "tmp_v20_audio.mp4")
    if all_sfx_times:
        fc_a = ["[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];"]
        ins = ["[a0]"]
        for i_s, ts in enumerate(all_sfx_times):
            ms = int(ts * 1000)
            fc_a.append(f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},volume=0.78[s{i_s}];")
            ins.append(f"[s{i_s}]")
        fc_a.append(f"{''.join(ins)}amix=inputs={len(ins)}:duration=first:normalize=0,aresample=48000[aout]")
        subprocess.run([
            "ffmpeg", "-y", "-i", input_video, "-i", sfx_wav,
            "-filter_complex", "".join(fc_a),
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            tmp_audio_vid
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        tmp_audio_vid = input_video

    cap = cv2.VideoCapture(tmp_audio_vid)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    esc_ass = ass_path.replace("\\", "/").replace(":", "\\:")
    esc_fonts = FONTS_DIR.replace("\\", "/").replace(":", "\\:")
    vf_final = f"subtitles='{esc_ass}':fontsdir='{esc_fonts}',format=yuv420p"

    cmd_render = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-i", tmp_audio_vid,
        "-map", "0:v:0", "-map", "1:a?",
        "-vf", vf_final,
        "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
        "-threads", "0", "-preset", "veryfast", "-crf", "20",
        "-c:a", "copy", "-movflags", "+faststart",
        output_video
    ]

    proc = subprocess.Popen(cmd_render, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    broll_player = BrollPlayer(broll_overlays, W, H, fps)
    pbar = tqdm(total=total_frames, desc="Rendering Cinema V20 PRO", unit="frm")

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t_sec = idx / fps
        global_prog = idx / max(1, total_frames - 1)

        cycle = (t_sec % 4.0) / 4.0
        breath_z = 1.0 + 0.038 * (0.5 - 0.5 * math.cos(cycle * 2.0 * math.pi))
        if breath_z > 1.002:
            nw, nh = int(W * breath_z), int(H * breath_z)
            zoomed = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            ox = (nw - W) // 2
            oy = int((nh - H) * 0.35)
            frame = zoomed[oy:oy + H, ox:ox + W]

        frame = broll_player.apply(frame, t_sec)

        for sp in split_events:
            if sp["start"] <= t_sec <= sp["end"]:
                prog = (t_sec - sp["start"]) / max(0.01, sp["end"] - sp["start"])
                frame = draw_split_screen_broll(frame, prog, sp["big_num"], sp["ar"], sp["en"], sp["col"])
                break

        if t_sec <= hook_dur and hook_title:
            hook_prog = t_sec / max(0.01, hook_dur)
            frame = apply_viral_hook_banner(frame, hook_prog, hook_title)

        for hd in hud_events:
            if hd["start"] <= t_sec <= hd["end"]:
                prog = (t_sec - hd["start"]) / max(0.01, hd["end"] - hd["start"])
                frame = apply_luxury_glass_hud_card(frame, prog, hd["icon"], hd["en"], hd["ar"], hd["col"])
                break

        if show_bar:
            frame = draw_top_progress_bar(frame, global_prog, bar_bgr)

        proc.stdin.write(frame.tobytes())
        idx += 1
        pbar.update(1)

    pbar.close()
    broll_player.release()
    cap.release()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg V20 Error:\n{err[-800:]}")

    if tmp_audio_vid != input_video and os.path.exists(tmp_audio_vid):
        os.remove(tmp_audio_vid)

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(output_video) / (1024 * 1024)
    click.secho(f"\nDONE V20 PRO! Saved: {output_video} ({size_mb:.2f} MB) in {elapsed:.1f}s", fg="green", bold=True)

if __name__ == "__main__":
    main()
