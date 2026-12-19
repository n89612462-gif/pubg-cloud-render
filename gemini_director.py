#!/usr/bin/env python3
import os
import re
import json
import urllib.request
import urllib.error
import subprocess
import click

BASE_DIR = os.path.expanduser("~/VideoStudio")
ENV_PATH = os.path.join(BASE_DIR, ".env")
GITIGNORE_PATH = os.path.join(BASE_DIR, ".gitignore")

def ensure_gitignore():
    entries = {".env", "*.key", "output/", "input/"}
    existing = set()
    if os.path.exists(GITIGNORE_PATH):
        with open(GITIGNORE_PATH, "r", encoding="utf-8") as f:
            existing = {line.strip() for line in f if line.strip()}
    missing = entries - existing
    if missing:
        with open(GITIGNORE_PATH, "a", encoding="utf-8") as f:
            for item in sorted(missing):
                f.write(item + "\n")

def load_gemini_api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val and val != "YOUR_API_KEY_HERE":
                        return val
    return ""

def call_gemini_director(chunks, api_key, model="gemini-3.5-flash-lite"):
    """
    إرسال مقاطع التفريغ مع أرقام IDs فقط إلى Gemini 3.5 Flash-Lite
    والحصول على خطة إخراجية مهيكلة 100% بصيغة JSON.
    """
    indexed_segments = [
        {"id": i, "start": round(float(c["start"]), 2), "end": round(float(c["end"]), 2), "text": c["text"].strip()}
        for i, c in enumerate(chunks) if c.get("text", "").strip()
    ]

    prompt = f"""أنت مخرج مونتاج سينمائي وخبير انتشار فيروسي (Viral Reels Director).
قم بتحليل تفريغ الفيديو التالي (مع الحفاظ التام على أرقام id وعدم تغيير الطوابع الزمنية):
{json.dumps(indexed_segments, ensure_ascii=False)}

المطلوب إرجاع كائن JSON صارم يحتوي على:
1. "hook_title": أقوى عنوان خطاف من 4 إلى 6 كلمات عربية جذابة لأول 3.2 ثوانٍ تلخص جوهر الفيديو وتمنع التمرير (تجنب التحيات مثل السلام عليكم).
2. "drop_ids": مصفوفة أرقام (integers) للمقاطع التي تمثل تلعثماً حقيقياً أو جملة فاشلة أعيدت لاحقاً (Retake/False Start). إذا لم يوجد تلعثم، أرجع مصفوفة فارغة [].
3. "corrected_segments": مصفوفة لكل المقاطع السليمة، كل عنصر فيه {{"id": int, "text": str}} بعد تصحيح الأخطاء الإملائية في اللهجة العربية والمصطلحات التقنية بدقة دون تغيير المعنى.
4. "hud_cards": مصفوفة من 2 إلى 3 بطاقات معرفية لأهم النقاط، كل بطاقة: {{"segment_id": int, "en_tag": str, "ar_title": str (بحد أقصى 4 كلمات)}}.
ملاحظة صارمة: راجع كل كلمة عربية بدقة إملائية 100% (تجنب سقوط الحروف مثل ترد -> تردد أو شارلني -> شاركوني).
5. "broll_cues": مصفوفة من 1 إلى 3 اقتراحات للقطات B-Roll في اللحظات المناسبة، كل اقتراح: {{"segment_id": int, "search_query_en": str (2-3 كلمات إنجليزية دقيقة للبحث في Pexels)}}.
6. "viral_kit": كائن يحتوي على:
   - "ctr_titles": مصفوفة من 3 عناوين غلاف نارية.
   - "caption": وصف قصير جذاب مع دعوة للتفاعل (CTA).
   - "hashtags": نص يحتوي على 6 هاشتاجات عربية وتقنية مستهدفة.
"""

    schema = {
        "type": "OBJECT",
        "properties": {
            "hook_title": {"type": "STRING"},
            "drop_ids": {"type": "ARRAY", "items": {"type": "INTEGER"}},
            "corrected_segments": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "id": {"type": "INTEGER"},
                        "text": {"type": "STRING"}
                    },
                    "required": ["id", "text"]
                }
            },
            "hud_cards": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "segment_id": {"type": "INTEGER"},
                        "en_tag": {"type": "STRING"},
                        "ar_title": {"type": "STRING"}
                    },
                    "required": ["segment_id", "en_tag", "ar_title"]
                }
            },
            "broll_cues": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "segment_id": {"type": "INTEGER"},
                        "search_query_en": {"type": "STRING"}
                    },
                    "required": ["segment_id", "search_query_en"]
                }
            },
            "viral_kit": {
                "type": "OBJECT",
                "properties": {
                    "ctr_titles": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "caption": {"type": "STRING"},
                    "hashtags": {"type": "STRING"}
                },
                "required": ["ctr_titles", "caption", "hashtags"]
            }
        },
        "required": ["hook_title", "drop_ids", "corrected_segments", "hud_cards", "broll_cues", "viral_kit"]
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
            "responseSchema": schema
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        raw_json = body["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(raw_json)

def remap_ai_plan_to_clean_chunks(ai_plan: dict, clean_chunks: list[dict]) -> dict:
    """Remap Gemini pre-cut segment_ids onto post-surgery chunk indices and timestamps."""
    if not ai_plan:
        return {}
    out = dict(ai_plan)
    if not clean_chunks:
        out["hud_cards"] = []
        out["broll_cues"] = []
        return out

    orig_to_new = {}
    for new_i, ch in enumerate(clean_chunks):
        oid = int(ch.get("orig_id", new_i))
        orig_to_new[oid] = new_i
    surviving_origs = sorted(orig_to_new.keys())

    def _remap_list(items):
        if not items:
            return []
        res, used_nids = [], set()
        for raw in items:
            item = dict(raw)
            try:
                oid = int(item.get("segment_id", -1))
            except (TypeError, ValueError):
                continue
            if oid in orig_to_new:
                nid = orig_to_new[oid]
            elif surviving_origs:
                nearest = min(surviving_origs, key=lambda k: abs(k - oid))
                if abs(nearest - oid) > 1:
                    continue
                nid = orig_to_new[nearest]
            else:
                continue
            if nid in used_nids:
                continue
            used_nids.add(nid)
            ch = clean_chunks[nid]
            item["orig_segment_id"] = oid
            item["segment_id"] = nid
            item["start"] = round(float(ch["start"]), 3)
            item["end"] = round(float(ch["end"]), 3)
            res.append(item)
        return res

    out["hud_cards"] = _remap_list(ai_plan.get("hud_cards") or [])
    out["broll_cues"] = _remap_list(ai_plan.get("broll_cues") or [])
    return out


@click.command()
@click.option("--video", "-v", "input_video", required=True)
@click.option("--transcript", "-t", "transcript_json", required=True)
@click.option("--out-video", "-ov", "output_video", required=True)
@click.option("--out-transcript", "-ot", "output_json", required=True)
@click.option("--out-plan", "-op", "plan_json", required=True)
def main(input_video, transcript_json, output_video, output_json, plan_json):
    input_video = os.path.expanduser(input_video)
    transcript_json = os.path.expanduser(transcript_json)
    output_video = os.path.expanduser(output_video)
    output_json = os.path.expanduser(output_json)
    plan_json = os.path.expanduser(plan_json)

    from transcript_adapter import load_canonical_transcript
    chunks = load_canonical_transcript(transcript_json).get("chunks", [])

    api_key = load_gemini_api_key()
    ai_plan = None

    if api_key and chunks:
        import time
        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        models_cascade = list(dict.fromkeys(([env_model] if env_model else []) + ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]))
        for m_name in models_cascade:
            try:
                click.secho(f"[Gemini AI Director] Calling {m_name} for semantic direction...", fg="magenta", bold=True)
                ai_plan = call_gemini_director(chunks, api_key, model=m_name)
                click.secho(f"  -> AI Viral Hook: '{ai_plan.get('hook_title')}'", fg="cyan", bold=True)
                click.secho(f"  -> AI Semantic Retakes Found: {ai_plan.get('drop_ids', [])}", fg="yellow")
                break
            except Exception as e:
                click.secho(f"  -> [{m_name}] busy ({e}), retrying next model...", fg="yellow")
                time.sleep(2)
        if not ai_plan:
            click.secho("[Gemini Fallback] All models temporarily busy. Switching seamlessly to Offline Engine...", fg="yellow")
    else:
        click.secho("[Offline Mode] No GEMINI_API_KEY set. Running local surgical engine...", fg="yellow")

    # إذا نجح Gemini، نطبق تصحيح النص الدلالي ثم نمرر النتيجة إلى auto_retake_surgeon للقص الجراحي الدقيق
    temp_corrected = transcript_json + ".ai_corrected.json"
    if ai_plan:
        corr_map = {item["id"]: item["text"] for item in ai_plan.get("corrected_segments", [])}
        drop_set = set(ai_plan.get("drop_ids", []))
        updated_chunks = []
        for idx, ch in enumerate(chunks):
            new_ch = dict(ch)
            new_ch["orig_id"] = idx
            if idx in corr_map and corr_map[idx].strip():
                new_ch["text"] = corr_map[idx].strip()
            # إذا حدد Gemini مقطعاً كـ retake، نضمن حذفه عبر تمرير علامة أو قصه مباشرة
            if idx not in drop_set:
                updated_chunks.append(new_ch)
            else:
                # نتركه في temp_corrected مع وسمه أو نقصه مباشرة عبر الجراح
                updated_chunks.append(new_ch)

        with open(temp_corrected, "w", encoding="utf-8") as f:
            json.dump({"chunks": updated_chunks, "forced_drop_ids": sorted(drop_set)}, f, indent=2, ensure_ascii=False)
    else:
        with open(temp_corrected, "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks}, f, indent=2, ensure_ascii=False)

    # استدعاء الجراح المحلي لتنفيذ القص المحاذي للإطارات وحساب الطوابع بدقة الملي ثانية
    subprocess.run([
        "python3", os.path.join(BASE_DIR, "auto_retake_surgeon.py"),
        "-v", input_video,
        "-t", temp_corrected,
        "-ov", output_video,
        "-ot", output_json,
        *(["--ai-active"] if ai_plan else [])
    ], check=True)

    if os.path.exists(temp_corrected):
        os.remove(temp_corrected)

    # إعادة ربط segment_id في خطة Gemini بالطوابع والأرقام الفعلية بعد القص الجراحي
    clean_chunks = []
    if os.path.exists(output_json):
        with open(output_json, "r", encoding="utf-8") as f_cl:
            clean_chunks = json.load(f_cl).get("chunks", [])
    final_plan = remap_ai_plan_to_clean_chunks(ai_plan, clean_chunks) if ai_plan else {}

    with open(plan_json, "w", encoding="utf-8") as f:
        json.dump(final_plan, f, indent=2, ensure_ascii=False)

    # إنشاء أو إثراء ملف Viral Kit بنتائج Gemini حتى لو كان ai_active=True
    if final_plan and "viral_kit" in final_plan:
        vk = final_plan["viral_kit"]
        kit_md_path = os.path.splitext(output_video)[0] + "_Viral_Kit.md"
        mode = "a" if os.path.exists(kit_md_path) else "w"
        with open(kit_md_path, mode, encoding="utf-8") as f:
            if mode == "w":
                f.write("# Viral Kit — VideoStudio AI Director\n\n")
                if final_plan.get("hook_title"):
                    f.write(f"**Hook Title:** {final_plan['hook_title']}\n")
            f.write("\n---\n\n## 4. توصيات المخرج الذكي (Gemini AI Viral Package)\n")
            f.write("### عناوين الغلاف المقترحة بالذكاء الاصطناعي:\n")
            for i_t, t_str in enumerate(vk.get("ctr_titles", []), 1):
                f.write(f"{i_t}. **{t_str}**\n")
            f.write(f"\n### الوصف والهاشتاجات:\n{vk.get('caption', '')}\n\n`{vk.get('hashtags', '')}`\n")

if __name__ == "__main__":
    main()
