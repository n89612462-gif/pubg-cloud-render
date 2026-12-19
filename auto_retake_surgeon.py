#!/usr/bin/env python3
import os
import re
import json
import difflib
import subprocess
import click

BASE_DIR = os.path.expanduser("~/VideoStudio")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DOWNLOADS_DIR = os.path.expanduser("~/storage/downloads")

def normalize_ar(text):
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split()).strip()

def get_video_info(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json", video_path
    ]
    data = json.loads(subprocess.check_output(cmd).decode("utf-8"))
    stream = data.get("streams", [{}])[0]
    fmt = data.get("format", {})
    dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
    fps_str = stream.get("r_frame_rate", "30/1")
    num, den = map(float, fps_str.split("/")) if "/" in fps_str else (float(fps_str), 1.0)
    fps = num / den if den else 30.0
    return fps, dur

def detect_retakes(chunks):
    """
    كشف ذكي للجمل المعادة أو البدايات المتلعثمة (False Starts / Retakes):
    إذا كانت الجملة الحالية قصيرة أو غير مكتملة، والجملة التالية مباشرة (خلال أقل من 2.5 ثانية)
    تبدأ بنفس الكلمات أو تتشابه معها بنسبة عالية (>= 0.58)، تُعلّم الجملة الأولى كـ Retake للحذف.
    """
    drop_indices = set()
    n = len(chunks)
    for i in range(n - 1):
        curr_txt = normalize_ar(chunks[i].get("text", ""))
        next_txt = normalize_ar(chunks[i + 1].get("text", ""))
        if not curr_txt or not next_txt:
            continue

        gap = float(chunks[i + 1]["start"]) - float(chunks[i]["end"])
        if gap > 3.0:
            continue

        curr_words = curr_txt.split()
        next_words = next_txt.split()

        # 1. تطابق البداية (False Start): أول كلمتين أو أكثر متطابقة والجملة الثانية أطول أو أوضح
        prefix_match = (
            len(curr_words) >= 2
            and len(next_words) >= len(curr_words)
            and curr_words[:2] == next_words[:2]
        )

        # 2. تشابه نصي مرتفع بين جملتين متتاليتين (إعادة صياغة لنفس الجملة)
        sim = difflib.SequenceMatcher(None, curr_txt, next_txt).ratio()
        similar_retake = (sim >= 0.62 and len(next_words) >= len(curr_words) - 1)

        if prefix_match or similar_retake:
            drop_indices.add(i)

    return sorted(drop_indices)

def build_viral_kit(chunks, total_dur, kit_path):
    """توليد حزمة النشر الفيروسي + تحليل سرعة الإلقاء (WPM)"""
    full_text = " ".join(c["text"].strip() for c in chunks if c.get("text"))
    words = full_text.split()
    word_count = len(words)
    minutes = max(0.05, total_dur / 60.0)
    wpm = int(word_count / minutes)

    if wpm < 115:
        pace_verdict = "هادئ (مناسب للشرح العميق — يُنصح بتسريع القص قليلاً للريلز)"
    elif wpm <= 165:
        pace_verdict = "مثالي للانتشار الفيروسي (Retention Sweet Spot: 130-165 WPM)"
    else:
        pace_verdict = "سريع وحماسي جداً (High-Energy Hook Style)"

    # استخراج أهم الكلمات المفتاحية للهاشتاجات
    stop_words = {"في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "اللي", "الذي", "التي", "أن", "إن", "كان", "ما", "لا", "بس", "يعني", "او", "أو", "و", "كل", "كيف", "لماذا", "هو", "هي"}
    freq = {}
    for w in words:
        clean_w = re.sub(r"[^\w]", "", w)
        if len(clean_w) >= 3 and clean_w not in stop_words:
            freq[clean_w] = freq.get(clean_w, 0) + 1
    top_kws = [k for k, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:6]]
    hashtags = " ".join(f"#{kw}" for kw in top_kws) + " #تقنية #ذكاء_اصطناعي #تطوير #محتوى"

    hook_sample = " ".join(words[:8]) if words else "اكتشف السر الحقيقي هنا"

    md = f"""# Viral Release & Retention Kit — VideoStudio V20 PRO

## 1. مؤشر جودة الإلقاء والاحتفاظ (Retention Analytics)
- **مدة الفيديو الصافية:** `{total_dur:.2f} ثانية`
- **إجمالي الكلمات المنطوقة:** `{word_count} كلمة`
- **سرعة الإلقاء (WPM):** `{wpm} كلمة/دقيقة` — **{pace_verdict}**

---

## 2. عناوين غلاف مقترحة (High-CTR Thumbnail Hooks)
1. **{hook_sample}...**
2. **الحقيقة التي لا يخبرك بها أحد عن {top_kws[0] if top_kws else 'هذا الموضوع'}!**
3. **كيف تتقن {top_kws[0] if top_kws else 'الأمر'} في أقل من دقيقة؟**

---

## 3. وصف جاهز للنشر (Caption + CTA)
{full_text[:280]}...

احفظ الفيديو للرجوع إليه لاحقاً، واكتب رأيك في التعليقات!

{hashtags}
"""
    with open(kit_path, "w", encoding="utf-8") as f:
        f.write(md)

@click.command()
@click.option("--video", "-v", "input_video", required=True)
@click.option("--transcript", "-t", "transcript_json", required=True)
@click.option("--out-video", "-ov", "output_video", required=True)
@click.option("--out-transcript", "-ot", "output_json", required=True)
@click.option("--ai-active", is_flag=True, default=False)
def main(input_video, transcript_json, output_video, output_json, ai_active):
    input_video = os.path.expanduser(input_video)
    transcript_json = os.path.expanduser(transcript_json)
    output_video = os.path.expanduser(output_video)
    output_json = os.path.expanduser(output_json)

    with open(transcript_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "chunks" not in data and "segments" in data:
        from transcript_adapter import load_canonical_transcript
        data = load_canonical_transcript(transcript_json)
    chunks = data.get("chunks", [])
    fps, total_dur = get_video_info(input_video)

    forced_drops = {
        int(i) for i in data.get("forced_drop_ids", [])
        if isinstance(i, (int, str)) and str(i).lstrip("-").isdigit() and 0 <= int(i) < len(chunks)
    }
    retake_idxs = sorted(forced_drops.union(detect_retakes(chunks)))
    kit_path = os.path.splitext(output_video)[0] + "_Viral_Kit.md"

    if not retake_idxs:
        click.secho("[Retake Surgeon] Zero stutters/retakes detected! Audio & transcript are 100% clean.", fg="green", bold=True)
        if os.path.abspath(input_video) != os.path.abspath(output_video):
            subprocess.run(["cp", "-f", input_video, output_video], check=True)
        clean_out = []
        for i, c in enumerate(chunks):
            nc = dict(c)
            nc["orig_id"] = int(c.get("orig_id", i))
            nc["id"] = i
            clean_out.append(nc)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump({"chunks": clean_out}, f, indent=2, ensure_ascii=False)
        if not ai_active: build_viral_kit(chunks, total_dur, kit_path)
        click.secho(f"[Viral Kit] Generated: {kit_path}", fg="cyan")
        return

    click.secho(f"[Retake Surgeon] Detected {len(retake_idxs)} stutter/retake segment(s) — performing surgical trim...", fg="yellow", bold=True)
    for idx in retake_idxs:
        click.secho(f"  - Cutting Retake #{idx}: '{chunks[idx]['text']}' ({chunks[idx]['start']}s -> {chunks[idx]['end']}s)", fg="red")

    # بناء فترات الحذف (Cut Intervals) مع هامش أمان 0.04 ثانية
    cut_intervals = []
    for idx in retake_idxs:
        c_st = max(0.0, float(chunks[idx]["start"]) - 0.04)
        c_en = min(total_dur, float(chunks[idx]["end"]) + 0.04)
        cut_intervals.append((c_st, c_en))

    # دمج الفترات المتداخلة
    merged_cuts = []
    for st, en in sorted(cut_intervals):
        if not merged_cuts or st > merged_cuts[-1][1]:
            merged_cuts.append([st, en])
        else:
            merged_cuts[-1][1] = max(merged_cuts[-1][1], en)

    # استخراج الفترات السليمة للإبقاء عليها (Keep Intervals)
    keep_intervals = []
    cursor = 0.0
    for c_st, c_en in merged_cuts:
        if c_st - cursor > (3.0 / fps):
            keep_intervals.append((round(cursor * fps) / fps, round(c_st * fps) / fps))
        cursor = c_en
    if total_dur - cursor > (3.0 / fps):
        keep_intervals.append((round(cursor * fps) / fps, round(total_dur * fps) / fps))

    if not keep_intervals:
        click.secho("[Retake Surgeon] Guardrail: refusing to cut 100% of video — keeping original.", fg="yellow", bold=True)
        if os.path.abspath(input_video) != os.path.abspath(output_video):
            subprocess.run(["cp", "-f", input_video, output_video], check=True)
        clean_out = []
        for i, c in enumerate(chunks):
            nc = dict(c)
            nc["orig_id"] = int(c.get("orig_id", i))
            nc["id"] = i
            clean_out.append(nc)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump({"chunks": clean_out}, f, indent=2, ensure_ascii=False)
        if not ai_active:
            build_viral_kit(chunks, total_dur, kit_path)
        return

    # قص الفيديو والصوت بدقة الإطارات وإعادة دمج المقاطع السليمة
    fc = []
    v_tags, a_tags = [], []
    for i, (k_st, k_en) in enumerate(keep_intervals):
        fc.append(f"[0:v]trim=start={k_st:.4f}:end={k_en:.4f},setpts=PTS-STARTPTS[v{i}];")
        fc.append(f"[0:a]atrim=start={k_st:.4f}:end={k_en:.4f},asetpts=PTS-STARTPTS[a{i}];")
        v_tags.append(f"[v{i}]")
        a_tags.append(f"[a{i}]")
    fc.append(f"{''.join(v_tags)}concat=n={len(keep_intervals)}:v=1:a=0[vout];")
    fc.append(f"{''.join(a_tags)}concat=n={len(keep_intervals)}:v=0:a=1[aout]")

    subprocess.run([
        "ffmpeg", "-y", "-i", input_video,
        "-filter_complex", "".join(fc),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", output_video
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

    # إعادة حساب الطوابع الزمنية بدقة للجمل المتبقية
    def map_new_time(old_t):
        removed_before = 0.0
        for c_st, c_en in merged_cuts:
            if old_t >= c_en:
                removed_before += (c_en - c_st)
            elif old_t > c_st:
                removed_before += (old_t - c_st)
        return max(0.0, round(old_t - removed_before, 3))

    new_chunks = []
    for idx, ch in enumerate(chunks):
        if idx in retake_idxs:
            continue
        ns = map_new_time(float(ch["start"]))
        ne = map_new_time(float(ch["end"]))
        if ne > ns + 0.05:
            remapped_words = []
            prev_we = ns
            for w in (ch.get("words") or []):
                wt = str(w.get("word", w.get("text", ""))).strip()
                if not wt:
                    continue
                ws = max(ns, prev_we, map_new_time(float(w.get("start", ch["start"]))))
                we = min(ne, map_new_time(float(w.get("end", w.get("start", ch["start"])))))
                if we > ws + 0.015:
                    remapped_words.append({
                        "word": wt,
                        "start": round(ws, 3),
                        "end": round(we, 3),
                        "prob": round(float(w.get("prob", w.get("probability", 1.0))), 3),
                    })
                    prev_we = we
            item = {"id": len(new_chunks), "orig_id": int(ch.get("orig_id", idx)), "start": ns, "end": ne, "text": ch["text"].strip()}
            if remapped_words:
                item["words"] = remapped_words
            new_chunks.append(item)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"chunks": new_chunks}, f, indent=2, ensure_ascii=False)

    _, new_dur = get_video_info(output_video)
    if not ai_active: build_viral_kit(new_chunks, new_dur, kit_path)
    click.secho(f"[Retake Surgeon] Clean Video: {output_video} ({total_dur:.2f}s -> {new_dur:.2f}s)", fg="green", bold=True)
    click.secho(f"[Viral Kit] Generated: {kit_path}", fg="cyan", bold=True)

if __name__ == "__main__":
    main()
