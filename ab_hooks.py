#!/usr/bin/env python3
"""
A/B Hook Variant Generator for VideoStudio.
Generates up to 3 distinct opening hook videos + clean cover thumbnails reusing
studio_vfx_v14.apply_viral_hook_banner() without double-burning banners.
"""
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import click
import cv2

BASE_DIR = os.path.expanduser("~/VideoStudio")
FONTS_DIR = os.path.join(BASE_DIR, "fonts")


def _esc_sub_path(path: str) -> str:
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _probe_media(path: str) -> dict:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", check=True,
    )
    data = json.loads(res.stdout)
    vs = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    aus = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not vs:
        raise RuntimeError(f"No video stream in: {path}")
    fps_raw = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "30/1"
    if "/" in fps_raw:
        n, d = fps_raw.split("/", 1)
        fps = float(n) / float(d) if float(d or 0) > 0 else 30.0
    else:
        fps = float(fps_raw or 30.0)
    if not math.isfinite(fps) or fps <= 0.5 or fps > 240.0:
        fps = 30.0
    dur = float(data.get("format", {}).get("duration") or vs.get("duration") or 0.0)
    return {
        "width": int(vs.get("width") or 1080),
        "height": int(vs.get("height") or 1920),
        "fps": fps,
        "duration": dur,
        "has_audio": aus is not None,
    }


def _short_hook(text: str, max_words: int = 7, max_chars: int = 58) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if not t:
        return ""
    words = t.split()
    if len(words) > max_words:
        t = " ".join(words[:max_words])
    if len(t) > max_chars:
        t = t[:max_chars].rsplit(" ", 1)[0].strip()
    return t


def pick_hook_titles(ai_plan: dict, chunks: list[dict], explicit_titles: list[str] | None = None, count: int = 3) -> list[str]:
    candidates: list[str] = []
    if explicit_titles:
        candidates.extend(explicit_titles)
    if ai_plan:
        if ai_plan.get("hook_title"):
            candidates.append(str(ai_plan["hook_title"]))
        vk = ai_plan.get("viral_kit") or {}
        for t in (vk.get("ctr_titles") or []):
            candidates.append(str(t))

    # Deduplicate while preserving order
    seen = set()
    picked: list[str] = []
    for raw in candidates:
        clean = _short_hook(raw)
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            picked.append(clean)
        if len(picked) >= count:
            return picked

    # Fallback variants derived directly from the first transcript sentences
    from studio_vfx_v14 import extract_hook_title
    base_hook = _short_hook(extract_hook_title(chunks))
    if base_hook and base_hook.lower() not in seen:
        picked.append(base_hook)
        seen.add(base_hook.lower())

    if len(picked) < count and chunks:
        first_line = _short_hook(chunks[0].get("text", ""), max_words=5)
        fallbacks = [
            f"الحقيقة وراء: {first_line}" if first_line else "السر الذي يغيّر النتيجة",
            f"ليش الكل يغلط هنا؟ {first_line}" if first_line else "قبل لا تبدأ.. شوف هذا",
            "الفرق الكامل خلال ثوانٍ!",
        ]
        for fb in fallbacks:
            clean = _short_hook(fb)
            if clean and clean.lower() not in seen:
                picked.append(clean)
                seen.add(clean.lower())
            if len(picked) >= count:
                break
    return picked[:count]


def _render_head_clip(
    input_video: str,
    head_out: str,
    cover_out: str,
    hook_text: str,
    info: dict,
    hook_dur: float,
    head_dur: float,
    ass_path: str | None = None,
) -> None:
    from studio_vfx_v14 import apply_viral_hook_banner

    W, H, fps = info["width"], info["height"], info["fps"]
    total_head_frames = max(1, int(round(head_dur * fps)))
    hook_frames = max(1, min(total_head_frames, int(round(hook_dur * fps))))
    cover_idx = max(0, hook_frames // 2)

    vf_parts = []
    if ass_path and os.path.exists(ass_path):
        esc_a = _esc_sub_path(ass_path)
        esc_f = _esc_sub_path(FONTS_DIR)
        vf_parts.append(f"subtitles='{esc_a}':fontsdir='{esc_f}'")
    vf_parts.append("format=yuv420p")

    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as err_f:
        err_path = err_f.name
        cmd = [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", f"{fps:.4f}", "-i", "-",
            *(["-t", f"{head_dur:.4f}", "-i", input_video, "-map", "0:v:0", "-map", "1:a:0"] if info["has_audio"] else ["-map", "0:v:0"]),
            "-vf", ",".join(vf_parts),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            *(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"] if info["has_audio"] else ["-an"]),
            "-shortest", "-movflags", "+faststart", head_out,
        ]
        cap = cv2.VideoCapture(input_video)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        cover_saved = False
        try:
            for f_idx in range(total_head_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != W or frame.shape[0] != H:
                    frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                if f_idx < hook_frames:
                    prog = f_idx / float(max(1, hook_frames - 1))
                    frame = apply_viral_hook_banner(frame, prog, hook_text)
                    if f_idx == cover_idx:
                        cv2.imwrite(cover_out, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        cover_saved = True
                assert proc.stdin is not None
                proc.stdin.write(frame.tobytes())
        finally:
            cap.release()
            if proc.stdin:
                proc.stdin.close()
        rc = proc.wait()

    try:
        err_txt = Path(err_path).read_text(encoding="utf-8", errors="replace")
    finally:
        if os.path.exists(err_path):
            os.remove(err_path)

    if rc != 0 or not os.path.exists(head_out) or os.path.getsize(head_out) < 5000:
        raise RuntimeError(f"FFmpeg head render failed ({rc}):\n{err_txt[-600:]}")
    if not cover_saved and os.path.exists(head_out):
        subprocess.run([
            "ffmpeg", "-hide_banner", "-y", "-ss", f"{hook_dur * 0.5:.3f}",
            "-i", head_out, "-frames:v", "1", "-q:v", "2", cover_out,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _concat_head_and_tail(head_mp4: str, tail_src: str, tail_start: float, out_mp4: str, info: dict) -> None:
    W, H, fps = info["width"], info["height"], info["fps"]
    has_a = info["has_audio"]
    if has_a:
        fc = (
            f"[0:v]scale={W}:{H},setsar=1,fps={fps:.4f},setpts=PTS-STARTPTS,format=yuv420p[v0];"
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a0];"
            f"[1:v]trim=start={tail_start:.4f},setpts=PTS-STARTPTS,scale={W}:{H},setsar=1,fps={fps:.4f},format=yuv420p[v1];"
            f"[1:a]atrim=start={tail_start:.4f},asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo[a1];"
            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[vout][aout]"
        )
        maps = ["-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    else:
        fc = (
            f"[0:v]scale={W}:{H},setsar=1,fps={fps:.4f},setpts=PTS-STARTPTS,format=yuv420p[v0];"
            f"[1:v]trim=start={tail_start:.4f},setpts=PTS-STARTPTS,scale={W}:{H},setsar=1,fps={fps:.4f},format=yuv420p[v1];"
            f"[v0][v1]concat=n=2:v=1:a=0[vout]"
        )
        maps = ["-map", "[vout]", "-an"]

    res = subprocess.run([
        "ffmpeg", "-hide_banner", "-y",
        "-i", head_mp4, "-i", tail_src,
        "-filter_complex", fc, *maps,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-movflags", "+faststart", out_mp4,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg concat failed:\n{res.stderr[-700:]}")


def generate_ab_hooks(
    input_video: str,
    out_dir: str,
    plan_path: str | None = None,
    transcript_path: str | None = None,
    ass_path: str | None = None,
    tail_video: str | None = None,
    explicit_titles: list[str] | None = None,
    mode: str = "preview",
    count: int = 3,
) -> dict:
    from studio_vfx_v14 import load_studio_config
    from transcript_adapter import load_canonical_transcript

    input_video = os.path.expanduser(input_video)
    out_dir_p = Path(out_dir).expanduser()
    out_dir_p.mkdir(parents=True, exist_ok=True)
    cfg = load_studio_config()
    info = _probe_media(input_video)

    hook_dur = min(float(cfg["video"].get("hook_duration_sec", 3.2)), max(0.8, info["duration"]))
    head_dur = min(info["duration"], hook_dur + (0.6 if mode == "preview" else 0.0))

    ai_plan = {}
    if plan_path and os.path.exists(os.path.expanduser(plan_path)):
        try:
            ai_plan = json.loads(Path(plan_path).expanduser().read_text(encoding="utf-8"))
        except Exception:
            ai_plan = {}

    chunks = []
    if transcript_path and os.path.exists(os.path.expanduser(transcript_path)):
        chunks = load_canonical_transcript(transcript_path).get("chunks", [])

    titles = pick_hook_titles(ai_plan, chunks, explicit_titles=explicit_titles, count=count)
    if not titles:
        raise RuntimeError("No hook titles available to generate A/B variants.")

    ass_p = os.path.expanduser(ass_path) if ass_path else None
    tail_src = os.path.expanduser(tail_video) if (tail_video and os.path.exists(os.path.expanduser(tail_video))) else input_video

    variants = []
    labels = ["A", "B", "C", "D", "E"]
    for idx, title in enumerate(titles):
        lbl = labels[idx] if idx < len(labels) else f"V{idx + 1}"
        cover_path = str(out_dir_p / f"hook_{lbl}_cover.jpg")
        out_mp4 = str(out_dir_p / f"hook_{lbl}_{mode}.mp4")

        if mode == "preview" or info["duration"] <= head_dur + 0.2:
            _render_head_clip(input_video, out_mp4, cover_path, title, info, hook_dur, head_dur, ass_path=ass_p)
        else:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tmp_head = tf.name
            try:
                _render_head_clip(input_video, tmp_head, cover_path, title, info, hook_dur, head_dur, ass_path=ass_p)
                _concat_head_and_tail(tmp_head, tail_src, head_dur, out_mp4, info)
            finally:
                if os.path.exists(tmp_head):
                    os.remove(tmp_head)

        variants.append({
            "label": lbl,
            "title": title,
            "mode": mode,
            "video": out_mp4,
            "cover": cover_path,
            "hook_duration_sec": round(hook_dur, 3),
        })

    manifest_path = out_dir_p / "ab_hooks_manifest.json"
    manifest = {"mode": mode, "input_video": input_video, "variants": variants}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


@click.command()
@click.option("--input", "-i", "input_video", required=True, help="Clean pre-banner video (e.g. vfx_input)")
@click.option("--out-dir", "-o", "out_dir", required=True, help="Directory to write hook variants & covers")
@click.option("--plan", "-p", "plan_path", default=None, help="Optional ai_director_plan.json")
@click.option("--transcript", "-t", "transcript_path", default=None, help="Optional canonical transcript JSON")
@click.option("--ass", "-a", "ass_path", default=None, help="Optional ASS subtitle file for burning captions on hooks")
@click.option("--tail-video", default=None, help="Optional rendered VFX video to pull tail (after hook_dur) in full mode")
@click.option("--title", "titles", multiple=True, help="Explicit hook title (repeat up to 3 times)")
@click.option("--mode", type=click.Choice(["preview", "full"]), default="preview", show_default=True)
@click.option("--count", default=3, show_default=True, type=int)
def main(input_video, out_dir, plan_path, transcript_path, ass_path, tail_video, titles, mode, count):
    """Generate 3 A/B Hook Openings + Cover Thumbnails using the Studio Glass Banner."""
    manifest = generate_ab_hooks(
        input_video=input_video, out_dir=out_dir, plan_path=plan_path,
        transcript_path=transcript_path, ass_path=ass_path, tail_video=tail_video,
        explicit_titles=list(titles) if titles else None, mode=mode, count=max(1, min(5, count)),
    )
    click.secho(f"[A/B Hooks] Generated {len(manifest['variants'])} ({mode}) variants -> {out_dir}", fg="green", bold=True)
    for v in manifest["variants"]:
        click.echo(f"  - Hook {v['label']}: {v['title']} -> {os.path.basename(v['video'])} | {os.path.basename(v['cover'])}")


if __name__ == "__main__":
    main()
