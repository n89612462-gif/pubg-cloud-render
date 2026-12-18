#!/usr/bin/env python3
from __future__ import annotations
import json, os, shutil, tempfile, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
from scipy import signal
import click

CONFIG = {
    "scan_fps": 20.0,
    "min_gap_sec": 3.5,
    "slowmo_window_sec": 0.85,
    "target_fps": 90,
    "min_beat_gap": 3.2,
    "max_anchors": 22,
}

# الهوية اللونية السينمائية (Cold Moody Film Look + Vignette)
CINEMATIC_GRADE_ACTION = (
    "eq=contrast=1.10:brightness=-0.015:saturation=0.88,"
    "colorbalance=rs=-0.03:gs=-0.01:bs=0.05:rm=0.00:gm=0.00:bm=0.02,"
    "vignette=PI/4.6"
)
CINEMATIC_GRADE_CALM = (
    "eq=contrast=1.06:brightness=-0.03:saturation=0.76,"
    "colorbalance=rs=-0.05:gs=-0.015:bs=0.07:rm=-0.015:gm=0.00:bm=0.03,"
    "vignette=PI/4.2"
)

def run_checked(cmd):
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "")[-4000:])
    return p

def probe_duration(path: Path) -> dict:
    data = json.loads(run_checked([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ]).stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    dur = float(data.get("format", {}).get("duration") or (v.get("duration") if v else 0.0) or 0.0)
    fps = 60.0
    if v:
        rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "60/1"
        num, den = map(float, rate.split("/")) if "/" in rate else (float(rate), 1.0)
        fps = num / max(den, 1e-6)
    return {"duration": dur, "fps": fps}

def detect_music_beats(wav_path: Path, max_beats: int) -> list[float]:
    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    sos = signal.butter(4, 180, btype="lowpass", fs=sr, output="sos")
    bass = signal.sosfiltfilt(sos, audio)
    hop = int(sr * 0.02)
    n_frames = len(bass) // hop
    env = np.sqrt(np.mean(bass[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    env = np.convolve(env, np.ones(5) / 5.0, mode="same")
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    thresh = float(np.percentile(onset, 80))
    min_dist = int(CONFIG["min_beat_gap"] / 0.02)
    peaks, _ = signal.find_peaks(onset, height=thresh, distance=min_dist)
    total_dur = len(audio) / sr
    return [float(p * 0.02) for p in peaks if 3.0 <= p * 0.02 <= total_dur - 3.0][:max_beats]

def detect_video_anchors(video_path: Path, info: dict, max_anchors: int) -> list[float]:
    fps = info["fps"]
    dur = info["duration"]
    step = max(1, int(round(fps / CONFIG["scan_fps"])))
    actual_fps = fps / step
    cap = cv2.VideoCapture(str(video_path))
    w, h = int(cap.get(3)), int(cap.get(4))
    cx1, cx2, cy1, cy2 = int(w * 0.43), int(w * 0.57), int(h * 0.39), int(h * 0.61)
    bx1, bx2, by1, by2 = int(w * 0.25), int(w * 0.75), int(h * 0.08), int(h * 0.32)
    kx1, kx2, ky1, ky2 = int(w * 0.02), int(w * 0.32), int(h * 0.14), int(h * 0.36)

    prev_b, prev_k, prev_hit = None, None, 0.0
    times, visual, idx = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            center = frame[cy1:cy2, cx1:cx2]
            hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            r1 = cv2.inRange(hsv, np.array([0, 105, 115]), np.array([13, 255, 255]))
            r2 = cv2.inRange(hsv, np.array([164, 105, 115]), np.array([180, 255, 255]))
            gold = cv2.inRange(hsv, np.array([14, 85, 140]), np.array([40, 255, 255]))
            area = max(1, center.shape[0] * center.shape[1])
            hit = ((np.count_nonzero(r1) + np.count_nonzero(r2)) * 2.1 + np.count_nonzero(gold) * 1.3) / area
            hit_spike = max(0.0, hit - prev_hit)
            prev_hit = hit

            b = cv2.cvtColor(frame[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
            bd = float(np.mean(cv2.absdiff(b, prev_b))) / 255.0 if prev_b is not None else 0.0
            prev_b = b

            k = cv2.cvtColor(frame[ky1:ky2, kx1:kx2], cv2.COLOR_BGR2GRAY)
            kd = float(np.mean(cv2.absdiff(k, prev_k))) / 255.0 if prev_k is not None else 0.0
            prev_k = k

            times.append(idx / fps)
            visual.append(min(1.5, hit_spike * 9.5 + bd * 2.8 + kd * 1.8))
        idx += 1
    cap.release()

    score = np.convolve(np.asarray(visual, dtype=np.float32), [0.2, 0.6, 0.2], mode="same")
    pos = score[score > 0.015]
    thresh = float(np.percentile(pos, 60)) if pos.size else 0.05
    rad = max(1, int(round(actual_fps * 0.25)))
    peaks = [
        (float(times[i]), float(score[i]))
        for i in range(1, len(score) - 1)
        if score[i] >= thresh and score[i] >= np.max(score[max(0, i - rad):min(len(score), i + rad + 1)])
    ]
    peaks.sort(key=lambda x: x[1], reverse=True)
    selected = []
    for t, s in peaks:
        if 2.0 <= t <= dur - 2.0 and all(abs(t - ot) >= CONFIG["min_gap_sec"] for ot, _ in selected):
            selected.append((t, s))
        if len(selected) >= max_anchors:
            break
    selected.sort()
    return [t for t, _ in selected]

def build_continuous_segments(v_dur: float, a_dur: float, v_anchors: list[float], a_beats: list[float]):
    n = min(len(v_anchors), len(a_beats))
    v_pts, a_pts = v_anchors[:n], a_beats[:n]
    sw = CONFIG["slowmo_window_sec"]

    pairs = [(0.0, 0.0, False)]
    for vt, at in zip(v_pts, a_pts):
        v_s = max(pairs[-1][0] + 0.15, vt - sw * 0.45)
        v_e = min(v_dur - 0.15, vt + sw * 0.55)
        slow_out = (v_e - v_s) * 2.15
        a_s = max(pairs[-1][1] + 0.15, at - slow_out * 0.40)
        a_e = min(a_dur - 0.25, a_s + slow_out)
        if v_e > v_s + 0.1 and a_e > a_s + 0.1:
            pairs.append((v_s, a_s, False))
            pairs.append((v_e, a_e, True))

    segments = []
    for i in range(1, len(pairs)):
        vs, as_, _ = pairs[i - 1]
        ve, ae, is_slow = pairs[i]
        if ve > vs + 0.02 and ae > as_ + 0.02:
            segments.append((vs, ve, as_, ae, is_slow))
    last_vs, last_as, _ = pairs[-1]
    if v_dur > last_vs + 0.02 and a_dur > last_as + 0.02:
        segments.append((last_vs, v_dur, last_as, a_dur, False))
    return segments

def render_segment(args):
    i, total, src, tmp, seg, tfps = args
    vs, ve, as_, ae, is_slow = seg
    in_len = ve - vs
    out_len = ae - as_
    pts_factor = out_len / max(in_len, 1e-4)
    c_path = tmp / f"seg_{i:03d}.mp4"

    # وضع scale قبل minterpolate لتسريع المعالجة + scd=none لتقليل الـ Ghosting في ألعاب FPS
    scale_pad = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,"
    )
    if is_slow or pts_factor >= 1.35:
        interp = f"minterpolate=fps={tfps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none,"
        grade = CINEMATIC_GRADE_ACTION
        tag = "IMPACT-90FPS"
    else:
        interp = f"fps={tfps},"
        grade = CINEMATIC_GRADE_CALM
        tag = "CALM-CINEMA"

    vf = (
        f"setpts={pts_factor:.5f}*(PTS-STARTPTS),"
        f"{scale_pad}"
        f"{interp}"
        f"{grade},setsar=1,format=yuv420p"
    )

    run_checked([
        "ffmpeg", "-hide_banner", "-y",
        "-ss", f"{vs:.4f}", "-t", f"{in_len:.4f}", "-i", str(src),
        "-an", "-vf", vf,
        "-t", f"{out_len:.4f}",
        "-fps_mode", "cfr", "-r", str(tfps),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        str(c_path)
    ])
    return i, c_path, f"  [{i}/{total}] {tag} | {vs:.1f}->{ve:.1f}s (out {out_len:.2f}s)"

@click.command()
@click.option("-i", "--input", "input_video", required=True)
@click.option("-a", "--audio", "input_audio", required=True)
@click.option("-o", "--output", "output_video", required=True)
@click.option("--max-clips", default=22, type=int)
@click.option("--workers", default=0, type=int, help="عدد المسارات المتوازية (0 = تلقائي)")
def main(input_video, input_audio, output_video, max_clips, workers):
    t0 = time.time()
    src = Path(input_video).resolve()
    aud = Path(input_audio).resolve()
    out = Path(output_video).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    v_info = probe_duration(src)
    a_info = probe_duration(aud)
    v_dur, a_dur = v_info["duration"], a_info["duration"]
    print(f"PRO CLOUD DIRECTOR | Video: {v_dur:.2f}s ({v_info['fps']:.1f}fps) | Audio: {a_dur:.2f}s")

    a_beats = detect_music_beats(aud, max_beats=max_clips)
    v_anchors = detect_video_anchors(src, v_info, max_anchors=max_clips)
    segments = build_continuous_segments(v_dur, a_dur, v_anchors, a_beats)

    n_workers = workers if workers > 0 else max(1, min(4, os.cpu_count() or 2))
    print(f"Detected {len(a_beats)} beats & {len(v_anchors)} anchors -> {len(segments)} segments | Workers: {n_workers}")

    tmp = Path(tempfile.mkdtemp(prefix="cloud_director_"))
    try:
        tfps = CONFIG["target_fps"]
        tasks = [(i, len(segments), src, tmp, seg, tfps) for i, seg in enumerate(segments, 1)]
        results = {}
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(render_segment, t) for t in tasks]
            for fut in as_completed(futs):
                i, c_path, msg = fut.result()
                results[i] = c_path
                print(msg)

        chunks = [results[i] for i in sorted(results)]
        lst = tmp / "list.txt"
        lst.write_text("\n".join(f"file '{c}'" for c in chunks), encoding="utf-8")
        merged = tmp / "merged.mp4"
        run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])

        # دمج الصوت مع Fade سينمائي + موازنة صوتية (loudnorm) تمنع التشويش عند البيس
        af = (
            f"afade=t=in:st=0:d=1.2,"
            f"afade=t=out:st={max(0, a_dur - 2.5):.4f}:d=2.5,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11"
        )
        run_checked([
            "ffmpeg", "-hide_banner", "-y", "-i", str(merged), "-i", str(aud),
            "-filter_complex", f"[1:a]{af}[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-shortest", "-movflags", "+faststart", str(out)
        ])
        elapsed = time.time() - t0
        print(f"DIRECTOR'S CUT DONE in {elapsed:.1f}s -> {out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
