#!/usr/bin/env python3
import os
import json
import urllib.request
import urllib.parse
import subprocess
import click

BASE_DIR = os.path.expanduser("~/VideoStudio")
BROLL_DIR = os.path.join(BASE_DIR, "assets", "broll")
os.makedirs(BROLL_DIR, exist_ok=True)

# قاموس استعلامات دقيقة مع كلمات إلزامية وكلمات مستبعدة لمنع النتائج العشوائية
TOPIC_MAP = [
    {
        "ar_keys": ["قمر", "أقمار", "الأقمار", "فضاء", "مدار"],
        "query": "International Space Station satellite orbiting Earth NASA",
        "must_have": ["satellite", "space station", "iss", "spacecraft", "orbit"],
        "exclude": ["solar system", "sun", "jupiter", "saturn", "mars", "venus", "mercury"],
        "prefix": "satellite_الأقمار_الصناعية"
    },
    {
        "ar_keys": ["بيانات", "تحليل", "خوارزم", "برمج", "ذكاء"],
        "query": "data visualization network algorithm simulation",
        "must_have": ["data", "network", "visualization", "algorithm", "graph", "simulation"],
        "exclude": ["solar", "animal", "bird"],
        "prefix": "data_تحليل_البيانات"
    },
    {
        "ar_keys": ["زلزال", "زلازل", "هزة", "أرضية", "عاصف", "عواصف", "كوارث"],
        "query": "hurricane cyclone from space NOAA NASA",
        "must_have": ["hurricane", "cyclone", "storm", "typhoon", "earthquake", "weather"],
        "exclude": ["solar system", "sun"],
        "prefix": "storm_العواصف_الزلازل"
    },
]

from pathlib import Path
import hashlib
import re

_QUERY_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "over", "that", "this", "shot",
    "video", "clip", "footage", "view", "close", "closeup", "slow", "motion",
    "stock", "background", "scene", "style", "cinematic", "dark", "light",
}
_DEFAULT_EXCLUDE = ["watermark", "logo", "cartoon", "drawing", "illustration", "audio", "podcast"]


def _slugify_query(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    if not slug:
        slug = hashlib.sha1((text or "broll").encode("utf-8")).hexdigest()[:10]
    return slug[:28].strip("_")


def _extract_must_have(query: str) -> list[str]:
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query or "")]
    filtered = [t for t in toks if t not in _QUERY_STOPWORDS]
    return filtered or toks or []


def _load_chunks_canonical(transcript_path: str) -> list[dict]:
    from transcript_adapter import load_canonical_transcript
    return load_canonical_transcript(transcript_path).get("chunks", [])


def extract_visual_queries(transcript_path, max_clips=3):
    chunks = _load_chunks_canonical(transcript_path)
    full_text = " ".join(c.get("text", "") for c in chunks)
    selected = []
    for item in TOPIC_MAP:
        if any(k in full_text for k in item.get("ar_keys", [])):
            selected.append(dict(item))
        if len(selected) >= max_clips:
            break
    return selected


def extract_cue_items(transcript_path: str, plan_path: str | None, max_clips: int = 3) -> list[dict]:
    """Prefer Gemini broll_cues mapped to canonical chunk timestamps; fallback to TOPIC_MAP."""
    chunks = _load_chunks_canonical(transcript_path)
    plan_file = Path(plan_path).expanduser() if plan_path else None
    if plan_file and plan_file.is_file():
        try:
            plan = json.loads(plan_file.read_text(encoding="utf-8"))
        except Exception:
            plan = {}
        cues = plan.get("broll_cues") or []
        if cues and chunks:
            by_id = {int(c.get("id", i)): c for i, c in enumerate(chunks)}
            items = []
            seen_queries = set()
            for cue in cues:
                q = str(cue.get("search_query_en", "")).strip()
                if not q or q.lower() in seen_queries:
                    continue
                raw_sid = cue.get("segment_id")
                try:
                    sid = int(raw_sid)
                except (TypeError, ValueError):
                    sid = -1
                ch = by_id.get(sid)
                if ch is None and 0 <= sid < len(chunks):
                    ch = chunks[sid]
                if ch is None:
                    continue
                seen_queries.add(q.lower())
                st = float(cue.get("start", ch["start"]))
                en = float(cue.get("end", max(st + 2.2, min(float(ch["end"]), st + 4.5))))
                items.append({
                    "prefix": f"cue_s{sid:03d}_{_slugify_query(q)}",
                    "query": q,
                    "must_have": _extract_must_have(q),
                    "exclude": list(_DEFAULT_EXCLUDE),
                    "segment_id": sid,
                    "start": round(st, 3),
                    "end": round(max(st + 1.2, en), 3),
                    "origin": "ai_broll_cue",
                })
                if len(items) >= max_clips:
                    break
            if items:
                return items

    fallback = extract_visual_queries(transcript_path, max_clips=max_clips)
    for item in fallback:
        item.setdefault("origin", "topic_map")
        item.setdefault("segment_id", None)
        item.setdefault("start", None)
        item.setdefault("end", None)
    return fallback


def _download_and_normalize(url: str, out_mp4: str, headers: dict, timeout: int = 25, max_bytes: int = 30_000_000) -> bool:
    raw_tmp = out_mp4 + ".raw"
    norm_tmp = out_mp4 + ".norm.mp4"
    try:
        req = urllib.request.Request(url, headers=headers)
        downloaded = 0
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(raw_tmp, "wb") as f_out:
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                downloaded += len(buf)
                if downloaded > max_bytes:
                    return False
                f_out.write(buf)
        if downloaded < 50_000:
            return False
        subprocess.run([
            "ffmpeg", "-hide_banner", "-y", "-i", raw_tmp, "-t", "5",
            "-vf", "scale=720:-2,fps=30,format=yuv420p",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-movflags", "+faststart", norm_tmp,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        if os.path.exists(norm_tmp) and os.path.getsize(norm_tmp) > 30_000:
            os.replace(norm_tmp, out_mp4)
            return True
        return False
    finally:
        for tmp_p in (raw_tmp, norm_tmp):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass


def fetch_from_pexels(item, out_mp4, api_key):
    url = f"https://api.pexels.com/videos/search?query={urllib.parse.quote(item['query'])}&per_page=5&orientation=portrait"
    headers = {"Authorization": api_key, "User-Agent": "VideoStudio/2.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for vid in data.get("videos", []):
        v_url_page = vid.get("url", "").lower()
        if any(ex in v_url_page for ex in item.get("exclude", [])):
            continue
        files = [f for f in (vid.get("video_files") or []) if f.get("link") and f.get("file_type", "video/mp4") == "video/mp4"]
        files.sort(key=lambda x: abs((x.get("width") or 0) - 720))
        if files and _download_and_normalize(files[0]["link"], out_mp4, {"User-Agent": "VideoStudio/2.0"}):
            return True
    return False


def fetch_from_wikimedia(item, out_mp4):
    """جلب فيديو حقيقي مع التحقق من العنوان وتنزيل آمن وموحّد الترميز"""
    search_url = (
        "https://commons.wikimedia.org/w/api.php?action=query&format=json"
        f"&generator=search&gsrsearch={urllib.parse.quote(item['query'] + ' filetype:video')}&gsrnamespace=6&gsrlimit=12"
        "&prop=videoinfo&viprop=url|size"
    )
    headers = {"User-Agent": "VideoStudioBot/2.1 (Termux)"}
    req = urllib.request.Request(search_url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    must_have = item.get("must_have") or _extract_must_have(item["query"])
    excludes = item.get("exclude") or _DEFAULT_EXCLUDE
    for _, page in pages.items():
        title = page.get("title", "").lower()
        if any(ex in title for ex in excludes):
            continue
        if must_have and not any(mh in title for mh in must_have):
            continue
        vinfo = (page.get("videoinfo") or [{}])[0]
        vurl = vinfo.get("url", "")
        size = int(vinfo.get("size") or 0)
        if vurl and 100_000 < size < 30_000_000:
            click.echo(f"     Matched verified title: {page.get('title')}")
            if _download_and_normalize(vurl, out_mp4, headers, timeout=35):
                return True
    return False


@click.command()
@click.option("--transcript", "-t", required=True)
@click.option("--plan", "-p", "plan_path", default=None, help="Optional ai_director_plan.json containing broll_cues")
@click.option("--manifest", "-m", "manifest_path", default=None, help="Output manifest JSON path (default: assets/broll/manifest.json)")
@click.option("--max-clips", default=3, show_default=True)
def main(transcript, plan_path, manifest_path, max_clips):
    transcript = os.path.expanduser(transcript)
    pexels_key = os.environ.get("PEXELS_API_KEY", "").strip()
    out_manifest = os.path.expanduser(manifest_path) if manifest_path else os.path.join(BROLL_DIR, "manifest.json")
    items = extract_cue_items(transcript, plan_path, max_clips=max_clips)

    click.secho(f"[Smart B-Roll Fetcher V3] Processing {len(items)} cue(s):", fg="cyan", bold=True)
    manifest_entries = []
    for item in items:
        prefix = item["prefix"]
        out_mp4 = os.path.join(BROLL_DIR, f"{prefix}.mp4")
        source = None
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 30_000:
            click.secho(f"  [Cached] {prefix}.mp4 already exists.", fg="green")
            source = "cached"
        else:
            click.echo(f"  -> Searching ({item['origin']}) for '{item['query']}'...")
            try:
                if pexels_key and fetch_from_pexels(item, out_mp4, pexels_key):
                    source = "pexels"
                elif fetch_from_wikimedia(item, out_mp4):
                    source = "wikimedia"
            except Exception as e:
                click.secho(f"     Warning: {e}", fg="yellow")

        if source:
            mb = os.path.getsize(out_mp4) / (1024 * 1024)
            click.secho(f"  [OK:{source}] {prefix}.mp4 ({mb:.2f} MB)", fg="green", bold=True)
            manifest_entries.append({
                "file": out_mp4,
                "filename": f"{prefix}.mp4",
                "query": item["query"],
                "origin": item["origin"],
                "source": source,
                "segment_id": item.get("segment_id"),
                "start": item.get("start"),
                "end": item.get("end"),
            })
        else:
            click.secho(f"  [Skip] No verified match found for '{prefix}'", fg="yellow")

    Path(out_manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as mf:
        json.dump({"clips": manifest_entries}, mf, ensure_ascii=False, indent=2)
    click.secho(f"[B-Roll Manifest] Saved {len(manifest_entries)} clip(s) -> {out_manifest}", fg="cyan")


if __name__ == "__main__":
    main()
