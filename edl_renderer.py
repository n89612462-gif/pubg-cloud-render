#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:] or f"Command failed: {' '.join(cmd)}")


def build_atempo_chain(speed: float) -> str:
    """يدعم أي سرعة لأن فلتر atempo في FFmpeg يقبل 0.5 إلى 2.0 فقط لكل مرحلة."""
    s = max(0.25, min(4.0, float(speed)))
    parts = []
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def render_clip(src: Path, clip: dict, out_file: Path) -> None:
    start = float(clip["start"])
    end = float(clip["end"])
    dur = max(0.2, end - start)
    speed = max(0.25, min(4.0, float(clip.get("speed", 1.0))))
    zoom = max(1.0, min(1.35, float(clip.get("zoom", 1.0))))
    lowpass = bool(clip.get("lowpass", False))

    v_filters = [f"setpts={1.0 / speed:.4f}*PTS"]
    if zoom > 1.01:
        v_filters.append(f"scale=iw*{zoom:.3f}:ih*{zoom:.3f}")
        v_filters.append(f"crop=iw/{zoom:.3f}:ih/{zoom:.3f}")
    v_filters.append("format=yuv420p")

    a_filters = [build_atempo_chain(speed)]
    if lowpass:
        a_filters.append("lowpass=f=900")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src),
        "-vf", ",".join(v_filters),
        "-af", ",".join(a_filters),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        str(out_file),
    ]
    run(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute edl.json using FFmpeg")
    ap.add_argument("--edl", default="edl.json")
    ap.add_argument("--output", default="output/ai_director_cut.mp4")
    args = ap.parse_args()

    edl_path = Path(args.edl)
    if not edl_path.exists():
        print(f"ERROR: EDL not found: {edl_path}", file=sys.stderr)
        return 1

    data = json.loads(edl_path.read_text(encoding="utf-8"))
    src = Path(data["input"])
    clips = data.get("clips") or []
    if not src.exists() or not clips:
        print("ERROR: missing input video or empty clips in EDL", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vs_edl_") as td:
        tmp = Path(td)
        parts = []
        for idx, clip in enumerate(clips):
            part = tmp / f"clip_{idx:02d}.mp4"
            render_clip(src, clip, part)
            parts.append(part)

        concat_file = tmp / "concat.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in parts),
            encoding="utf-8",
        )
        run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c", "copy", "-movflags", "+faststart",
            str(out_path),
        ])

    print(f"OK: rendered {out_path} ({len(clips)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
