#!/usr/bin/env python3
"""Automated Quality Control gate for VideoStudio cloud renders (stdlib only)."""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")


def parse_rate(rate: str | None) -> float:
    if not rate or rate in ("0/0", "N/A"):
        return 0.0
    if "/" in rate:
        n, d = rate.split("/", 1)
        return float(n) / max(float(d), 1e-6)
    return float(rate)


def add_check(checks: list[dict], name: str, status: str, detail: str, value=None):
    checks.append({"name": name, "status": status, "detail": detail, "value": value})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--report", default="qc_report.json")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--target-lufs", type=float, default=-14.0)
    ap.add_argument("--warn-drift-ms", type=float, default=40.0)
    ap.add_argument("--fail-drift-ms", type=float, default=120.0)
    ap.add_argument("--require-audio", action="store_true", default=True)
    ap.add_argument("--soft", action="store_true", help="Always exit 0 even on FAIL")
    args = ap.parse_args()

    path = Path(args.input).resolve()
    checks: list[dict] = []

    if not path.is_file() or path.stat().st_size < 100_000:
        add_check(checks, "file_exists", "FAIL", f"Missing or tiny output file: {path}")
        report = {"file": str(path), "status": "FAIL", "checks": checks}
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return 0 if args.soft else 1

    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    add_check(checks, "file_size", "PASS", f"{size_mb} MB", size_mb)

    probe = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    if probe.returncode != 0:
        add_check(checks, "ffprobe", "FAIL", probe.stderr[-800:])
        report = {"file": str(path), "status": "FAIL", "checks": checks}
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if args.soft else 1

    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt_dur = float(info.get("format", {}).get("duration") or 0.0)

    if not v:
        add_check(checks, "video_stream", "FAIL", "No video stream found")
    else:
        vw, vh = int(v.get("width") or 0), int(v.get("height") or 0)
        vfps = round(parse_rate(v.get("avg_frame_rate") or v.get("r_frame_rate")), 2)
        if args.width and args.height and (vw != args.width or vh != args.height):
            add_check(checks, "resolution", "FAIL", f"Expected {args.width}x{args.height}, got {vw}x{vh}", f"{vw}x{vh}")
        else:
            add_check(checks, "resolution", "PASS", f"{vw}x{vh} @ {vfps}fps ({v.get('codec_name')})", f"{vw}x{vh}@{vfps}")

    if not a:
        add_check(checks, "audio_stream", "FAIL" if args.require_audio else "WARN", "No audio stream found")
    else:
        add_check(checks, "audio_stream", "PASS", f"{a.get('codec_name')} {a.get('sample_rate')}Hz ch={a.get('channels')}")

    # A/V duration drift check
    if v and a:
        v_dur = float(v.get("duration") or fmt_dur)
        a_dur = float(a.get("duration") or fmt_dur)
        drift_ms = round(abs(v_dur - a_dur) * 1000.0, 1)
        if drift_ms > args.fail_drift_ms:
            add_check(checks, "av_drift", "FAIL", f"Drift {drift_ms}ms > {args.fail_drift_ms}ms (v={v_dur:.3f}s, a={a_dur:.3f}s)", drift_ms)
        elif drift_ms > args.warn_drift_ms:
            add_check(checks, "av_drift", "WARN", f"Drift {drift_ms}ms (v={v_dur:.3f}s, a={a_dur:.3f}s)", drift_ms)
        else:
            add_check(checks, "av_drift", "PASS", f"Drift {drift_ms}ms (v={v_dur:.3f}s, a={a_dur:.3f}s)", drift_ms)

    # Loudness check via ebur128
    if a:
        loud = run([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-filter_complex", "ebur128=peak=true", "-f", "null", "-"
        ])
        summary = loud.stderr.split("Summary:")[-1] if "Summary:" in loud.stderr else loud.stderr
        m_i = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary)
        m_p = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", summary)
        if m_i:
            lufs = float(m_i[-1])
            peak = float(m_p[-1]) if m_p else None
            diff = abs(lufs - args.target_lufs)
            status = "PASS" if diff <= 1.5 else ("WARN" if diff <= 3.5 else "FAIL")
            if peak is not None and peak > -0.2 and status == "PASS":
                status = "WARN"
            add_check(checks, "loudness", status, f"Integrated {lufs} LUFS (target {args.target_lufs}), Peak {peak} dBFS", {"lufs": lufs, "peak_dbfs": peak})
        else:
            add_check(checks, "loudness", "WARN", "Could not parse ebur128 summary")

    # Black frames check
    blk = run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-vf", "blackdetect=d=0.6:pix_th=0.05", "-an", "-f", "null", "-"
    ])
    blacks = re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)", blk.stderr)
    max_blk = max((float(d) for _, _, d in blacks), default=0.0)
    if max_blk >= 2.0:
        add_check(checks, "black_frames", "FAIL", f"{len(blacks)} black segment(s), longest {max_blk:.2f}s", max_blk)
    elif blacks:
        add_check(checks, "black_frames", "WARN", f"{len(blacks)} black segment(s), longest {max_blk:.2f}s", max_blk)
    else:
        add_check(checks, "black_frames", "PASS", "No black segments >= 0.6s", 0.0)

    statuses = {c["status"] for c in checks}
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    report = {"file": str(path), "duration_sec": round(fmt_dur, 3), "status": overall, "checks": checks}

    out_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== QC GATE: {overall} ===", flush=True)
    for c in checks:
        print(f"  [{c['status']}] {c['name']}: {c['detail']}", flush=True)
    return 0 if (overall != "FAIL" or args.soft) else 1


if __name__ == "__main__":
    sys.exit(main())
