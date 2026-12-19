#!/usr/bin/env python3
"""
Smart 9:16 Reframe Engine for VideoStudio (Termux-optimized).
Modes:
  - auto     : Face tracking (if Haar cascade available & face found) else motion/edge saliency.
  - face     : Frontal face tracking with previous-position stickiness.
  - motion   : Motion + edge-saliency centroid (ideal for vehicles, action, B-roll).
  - center   : Locked center crop.
  - blur-pad : Keep full horizontal frame uncropped over a dimmed blurred 9:16 canvas (HUD/UI safe).
"""
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import click
import cv2
import numpy as np


def _even(n: float | int) -> int:
    return max(2, int(round(float(n))) & ~1)


def _probe_video(path: str) -> dict:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", check=True,
    )
    data = json.loads(res.stdout)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise RuntimeError(f"No video stream found in: {path}")

    fps_raw = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    if "/" in fps_raw:
        num, den = fps_raw.split("/", 1)
        fps = float(num) / float(den) if float(den or 0) > 0 else 30.0
    else:
        fps = float(fps_raw or 30.0)
    if not math.isfinite(fps) or fps <= 0.5 or fps > 240.0:
        fps = 30.0

    dur = float(data.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return {
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": fps,
        "duration": dur,
        "has_audio": a_stream is not None,
        "audio_codec": (a_stream or {}).get("codec_name", ""),
        "audio_sr": int((a_stream or {}).get("sample_rate") or 0),
    }


def _audio_flags(info: dict) -> list[str]:
    if not info["has_audio"]:
        return ["-an"]
    if info["audio_codec"] == "aac" and info["audio_sr"] == 48000:
        return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]


def _load_face_cascade():
    candidates = [
        os.path.expanduser("~/VideoStudio/models/haarcascade_frontalface_default.xml"),
        "/data/data/com.termux/files/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    ]
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.insert(0, os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    for c_path in candidates:
        try:
            if os.path.exists(c_path) and os.path.getsize(c_path) > 50_000:
                cc = cv2.CascadeClassifier(c_path)
                if not cc.empty():
                    return cc
        except Exception:
            continue
    return None


def _detect_face_x(cascade, gray_small: np.ndarray, prev_norm_x: float) -> float | None:
    faces = cascade.detectMultiScale(
        gray_small, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24)
    )
    if faces is None or len(faces) == 0:
        return None
    sw = float(gray_small.shape[1])
    best_score = -1.0
    best_nx = None
    for (fx, fy, fw, fh) in faces:
        cx_norm = (fx + fw * 0.5) / sw
        area = float(fw * fh)
        # Prefer larger face, mildly sticky to previous horizontal target
        proximity = 1.0 - 0.35 * abs(cx_norm - prev_norm_x)
        score = area * max(0.5, proximity)
        if score > best_score:
            best_score = score
            best_nx = cx_norm
    return best_nx


def _compute_saliency_x(gray_small: np.ndarray, prev_gray: np.ndarray | None) -> tuple[float | None, bool]:
    """Return normalized subject X [0..1] via motion+edge energy and hard scene-cut flag."""
    sw = gray_small.shape[1]
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    edge_col = np.mean(np.sqrt(gx * gx + gy * gy), axis=0)
    edge_max = float(np.max(edge_col))
    edge_norm = edge_col / edge_max if edge_max > 1e-4 else np.zeros(sw, dtype=np.float32)

    scene_cut = False
    if prev_gray is not None and prev_gray.shape == gray_small.shape:
        diff = cv2.absdiff(gray_small, prev_gray)
        mad = float(np.mean(diff))
        hist_cur = cv2.calcHist([gray_small], [0], None, [32], [0, 256])
        hist_prv = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
        cv2.normalize(hist_cur, hist_cur)
        cv2.normalize(hist_prv, hist_prv)
        corr = float(cv2.compareHist(hist_cur, hist_prv, cv2.HISTCMP_CORREL))
        scene_cut = (corr < 0.45 and mad > 24.0) or mad > 68.0
        diff_col = np.mean(diff.astype(np.float32), axis=0)
        diff_max = float(np.max(diff_col))
        diff_norm = diff_col / diff_max if diff_max > 4.0 else np.zeros(sw, dtype=np.float32)
        energy = (0.65 * diff_norm + 0.35 * edge_norm) if diff_max > 4.0 else edge_norm
    else:
        energy = edge_norm

    total = float(np.sum(energy))
    if total < 1e-3:
        return None, scene_cut
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    # Power weighting suppresses widespread low-level background noise
    w = np.power(np.clip(energy, 0.0, None), 1.6)
    w_sum = float(np.sum(w))
    if w_sum < 1e-4:
        return None, scene_cut
    cx_norm = float(np.sum(xs * w) / w_sum)
    return cx_norm, scene_cut


def analyze_track(
    input_video: str,
    mode: str = "auto",
    out_w: int = 1080,
    out_h: int = 1920,
    sample_fps: float = 6.0,
    smooth_alpha: float = 0.28,
    deadzone_ratio: float = 0.035,
    center_bias: float = 0.12,
) -> dict:
    """Analyze video frames and produce a smoothed, scene-cut-aware crop trajectory."""
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 0.5 or fps > 240.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    target_ar = float(out_w) / float(out_h)
    src_ar = float(W) / float(H)

    if src_ar > target_ar:
        # Landscape / wider than 9:16 -> track horizontally (x)
        axis = "x"
        crop_h = _even(H)
        crop_w = _even(min(W, H * target_ar))
    else:
        # Taller than 9:16 -> crop vertically (y) biased slightly upward for headroom
        axis = "y"
        crop_w = _even(W)
        crop_h = _even(min(H, W / target_ar))

    max_x = max(0, (W - crop_w) & ~1)
    max_y = max(0, (H - crop_h) & ~1)
    default_y = _even(max_y * 0.40) if axis == "y" else 0

    cascade = _load_face_cascade() if mode in ("auto", "face") else None
    face_available = cascade is not None

    if mode == "center" or max_x == 0:
        cap.release()
        cx = max_x // 2
        cx = (cx // 2) * 2
        return {
            "source_w": W, "source_h": H, "fps": round(fps, 4),
            "crop_w": crop_w, "crop_h": crop_h,
            "out_w": _even(out_w), "out_h": _even(out_h),
            "axis": axis, "mode": mode, "face_detector": face_available,
            "y_fixed": default_y,
            "samples": [{"t": 0.0, "frame": 0, "x": cx, "y": default_y, "src": "center", "cut": False}],
        }

    step = max(1, int(round(fps / max(1.0, sample_fps))))
    cur_nx = 0.5
    prev_gray = None
    samples = []
    frame_idx = 0

    while True:
        if frame_idx % step != 0:
            ok = cap.grab()
            if not ok:
                break
            frame_idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break

        small_w = min(320, W)
        small_h = max(18, int(round(H * (small_w / float(W)))))
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        sal_nx, is_cut = _compute_saliency_x(gray, prev_gray)
        prev_gray = gray

        src_tag = "hold"
        raw_nx = None
        if cascade is not None and mode in ("auto", "face"):
            raw_nx = _detect_face_x(cascade, gray, cur_nx)
            if raw_nx is not None:
                src_tag = "face"
        if raw_nx is None and mode in ("auto", "motion", "face"):
            if sal_nx is not None:
                # Apply mild center bias only on motion/saliency (not locked faces)
                raw_nx = (1.0 - center_bias) * sal_nx + center_bias * 0.5
                src_tag = "motion"

        if raw_nx is not None:
            if not samples or is_cut:
                cur_nx = raw_nx
            elif abs(raw_nx - cur_nx) > deadzone_ratio:
                cur_nx = cur_nx + smooth_alpha * (raw_nx - cur_nx)

        # Convert normalized center X -> clamped even crop left X
        crop_x = int(round(cur_nx * W - crop_w * 0.5))
        crop_x = max(0, min(max_x, crop_x))
        crop_x = (crop_x // 2) * 2
        samples.append({
            "t": round(frame_idx / fps, 4),
            "frame": frame_idx,
            "x": crop_x,
            "y": default_y,
            "src": src_tag,
            "cut": bool(is_cut),
        })
        frame_idx += 1

    cap.release()
    if not samples:
        samples = [{"t": 0.0, "frame": 0, "x": (max_x // 4) * 2, "y": default_y, "src": "center", "cut": False}]

    return {
        "source_w": W, "source_h": H, "fps": round(fps, 4),
        "total_frames": total_frames or frame_idx,
        "crop_w": crop_w, "crop_h": crop_h,
        "out_w": _even(out_w), "out_h": _even(out_h),
        "axis": axis, "mode": mode, "face_detector": face_available,
        "y_fixed": default_y,
        "samples": samples,
    }


def _interpolate_x_at(samples: list[dict], t_sec: float) -> int:
    if len(samples) == 1 or t_sec <= samples[0]["t"]:
        return int(samples[0]["x"])
    if t_sec >= samples[-1]["t"]:
        return int(samples[-1]["x"])
    # Binary search
    lo, hi = 0, len(samples) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if samples[mid]["t"] <= t_sec:
            lo = mid
        else:
            hi = mid
    a, b = samples[lo], samples[hi]
    if b.get("cut"):
        return int(a["x"])
    dt = float(b["t"]) - float(a["t"])
    if dt <= 1e-6:
        return int(b["x"])
    ratio = (t_sec - float(a["t"])) / dt
    x_val = float(a["x"]) + ratio * (float(b["x"]) - float(a["x"]))
    return (int(round(x_val)) // 2) * 2


def _write_sendcmd_script(track: dict, cmd_path: str) -> int:
    samples = track["samples"]
    fps = float(track["fps"])
    max_x = max(0, (track["source_w"] - track["crop_w"]) & ~1)
    n_frames = max(1, int(track.get("total_frames") or math.ceil(samples[-1]["t"] * fps) + 1))

    lines = []
    prev_x = None
    for f_idx in range(n_frames):
        t_sec = f_idx / fps
        x = max(0, min(max_x, _interpolate_x_at(samples, t_sec)))
        if x != prev_x:
            lines.append(f"{t_sec:.4f} crop@rf x {x};")
            prev_x = x
    Path(cmd_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _render_blur_pad(input_video: str, output_video: str, info: dict, out_w: int, out_h: int) -> str:
    fc = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h},gblur=sigma=28,eq=brightness=-0.16:saturation=0.90[bg_out];"
        f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos[fg_out];"
        f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2,format=yuv420p[vout]"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-y", "-i", input_video,
        "-filter_complex", fc, "-map", "[vout]",
        *(["-map", "0:a:0"] if info["has_audio"] else []),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        *_audio_flags(info), "-movflags", "+faststart", output_video,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"blur-pad FFmpeg failed:\n{res.stderr[-600:]}")
    return "blur-pad"


def _render_tracked_sendcmd(input_video: str, output_video: str, info: dict, track: dict) -> bool:
    cw, ch = track["crop_w"], track["crop_h"]
    ow, oh = track["out_w"], track["out_h"]
    init_x = int(track["samples"][0]["x"])
    y_fix = int(track["y_fixed"])

    with tempfile.NamedTemporaryFile("w", suffix=".cmd", delete=False, encoding="utf-8") as tf:
        cmd_path = tf.name
    try:
        changes = _write_sendcmd_script(track, cmd_path)
        esc_cmd = cmd_path.replace("\\", "/").replace(":", "\\:")
        if changes <= 1:
            vf = f"crop=w={cw}:h={ch}:x={init_x}:y={y_fix},scale={ow}:{oh}:flags=lanczos,format=yuv420p"
        else:
            vf = (
                f"sendcmd=f='{esc_cmd}',"
                f"crop@rf=w={cw}:h={ch}:x={init_x}:y={y_fix},"
                f"scale={ow}:{oh}:flags=lanczos,format=yuv420p"
            )
        cmd = [
            "ffmpeg", "-hide_banner", "-y", "-i", input_video,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            *_audio_flags(info), "-movflags", "+faststart", output_video,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
        return res.returncode == 0 and os.path.exists(output_video) and os.path.getsize(output_video) > 5000
    finally:
        if os.path.exists(cmd_path):
            try:
                os.remove(cmd_path)
            except OSError:
                pass


def _render_tracked_pipe(input_video: str, output_video: str, info: dict, track: dict) -> str:
    cw, ch = track["crop_w"], track["crop_h"]
    ow, oh = track["out_w"], track["out_h"]
    y_fix = int(track["y_fixed"])
    fps = float(track["fps"])
    max_x = max(0, (track["source_w"] - cw) & ~1)
    samples = track["samples"]

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for pipe render: {input_video}")

    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as err_f:
        err_path = err_f.name
        cmd = [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{ow}x{oh}", "-r", f"{fps:.4f}", "-i", "-",
            *(["-i", input_video, "-map", "0:v:0", "-map", "1:a:0"] if info["has_audio"] else ["-map", "0:v:0"]),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            *_audio_flags(info), "-movflags", "+faststart", output_video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        f_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                x = max(0, min(max_x, _interpolate_x_at(samples, f_idx / fps)))
                cropped = frame[y_fix:y_fix + ch, x:x + cw]
                if cropped.shape[1] != ow or cropped.shape[0] != oh:
                    cropped = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
                assert proc.stdin is not None
                proc.stdin.write(cropped.tobytes())
                f_idx += 1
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
    if rc != 0:
        raise RuntimeError(f"Pipe reframe FFmpeg failed ({rc}):\n{err_txt[-600:]}")
    return "pipe"


def reframe_video(
    input_video: str,
    output_video: str,
    mode: str = "auto",
    out_w: int = 1080,
    out_h: int = 1920,
    save_track: str | None = None,
    engine: str = "auto",
) -> dict:
    input_video = os.path.expanduser(input_video)
    output_video = os.path.expanduser(output_video)
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = _even(out_w), _even(out_h)

    info = _probe_video(input_video)
    if mode == "blur-pad":
        used = _render_blur_pad(input_video, output_video, info, out_w, out_h)
        return {"engine": used, "mode": mode, "out_w": out_w, "out_h": out_h, "track": None}

    track = analyze_track(input_video, mode=mode, out_w=out_w, out_h=out_h)
    if save_track:
        tp = Path(save_track).expanduser()
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(track, ensure_ascii=False, indent=2), encoding="utf-8")

    used_engine = None
    if engine in ("auto", "sendcmd"):
        if _render_tracked_sendcmd(input_video, output_video, info, track):
            used_engine = "sendcmd"
        elif engine == "sendcmd":
            raise RuntimeError("FFmpeg sendcmd crop engine failed.")
    if used_engine is None:
        used_engine = _render_tracked_pipe(input_video, output_video, info, track)

    return {"engine": used_engine, "mode": mode, "out_w": out_w, "out_h": out_h, "track": track}


@click.command()
@click.option("--input", "-i", "input_video", required=True)
@click.option("--output", "-o", "output_video", required=True)
@click.option("--mode", type=click.Choice(["auto", "face", "motion", "center", "blur-pad"]), default="auto", show_default=True)
@click.option("--width", "out_w", default=1080, show_default=True, type=int)
@click.option("--height", "out_h", default=1920, show_default=True, type=int)
@click.option("--engine", type=click.Choice(["auto", "sendcmd", "pipe"]), default="auto", show_default=True)
@click.option("--save-track", default=None, help="Optional JSON path to save analyzed crop trajectory")
def main(input_video, output_video, mode, out_w, out_h, engine, save_track):
    """Smart 9:16 Reframe Engine (Subject Tracking + EMA + Scene-Cut Snap + Blur-Pad)."""
    result = reframe_video(
        input_video, output_video, mode=mode, out_w=out_w, out_h=out_h,
        save_track=save_track, engine=engine,
    )
    mb = os.path.getsize(output_video) / (1024 * 1024)
    trk = result["track"]
    if trk:
        xs = [s["x"] for s in trk["samples"]]
        click.secho(
            f"[Smart Reframe] {result['engine']} | mode={mode} | face={trk['face_detector']} "
            f"| x={min(xs)}..{max(xs)} | {output_video} ({mb:.2f} MB)",
            fg="green", bold=True,
        )
    else:
        click.secho(f"[Smart Reframe] {result['engine']} | {output_video} ({mb:.2f} MB)", fg="green", bold=True)


if __name__ == "__main__":
    main()
