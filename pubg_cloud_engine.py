#!/usr/bin/env python3
from __future__ import annotations
import os, json, shutil, tempfile, subprocess
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
from scipy import signal
import click

CONFIG = {
    "scan_fps": 20.0,
    "min_gap_sec": 1.60,
    "pre_shot_sec": 1.15,
    "post_shot_sec": 0.85,
    "slowmo_factor": 0.40,
    "slowmo_window_sec": 0.60,
    "target_fps": 90,
}

def run_checked(cmd):
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "")[-4000:])
    return p

def probe_video(path):
    data = json.loads(run_checked([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ]).stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "60/1"
    num, den = map(float, rate.split("/")) if "/" in rate else (float(rate), 1.0)
    return {
        "width": int(v["width"]), "height": int(v["height"]),
        "fps": num / max(den, 1e-6),
        "duration": float(v.get("duration") or data.get("format", {}).get("duration") or 0.0),
        "has_audio": a is not None,
    }

def detect_enemy_drops(video_path, info, target_clips=24):
    fps = info["fps"]
    step = max(1, int(round(fps / CONFIG["scan_fps"])))
    actual_fps = fps / step
    cap = cv2.VideoCapture(str(video_path))
    w, h = int(cap.get(3)), int(cap.get(4))
    cx1, cx2, cy1, cy2 = int(w*0.43), int(w*0.57), int(h*0.39), int(h*0.61)
    bx1, bx2, by1, by2 = int(w*0.25), int(w*0.75), int(h*0.08), int(h*0.32)
    kx1, kx2, ky1, ky2 = int(w*0.02), int(w*0.32), int(h*0.14), int(h*0.36)

    prev_b, prev_k, prev_hit = None, None, 0.0
    times, visual, idx = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % step == 0:
            center = frame[cy1:cy2, cx1:cx2]
            hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            r1 = cv2.inRange(hsv, np.array([0,105,115]), np.array([13,255,255]))
            r2 = cv2.inRange(hsv, np.array([164,105,115]), np.array([180,255,255]))
            gold = cv2.inRange(hsv, np.array([14,85,140]), np.array([40,255,255]))
            area = max(1, center.shape[0]*center.shape[1])
            hit = ((np.count_nonzero(r1)+np.count_nonzero(r2))*2.1 + np.count_nonzero(gold)*1.3) / area
            hit_spike = max(0.0, hit - prev_hit)
            prev_hit = hit
            b = cv2.cvtColor(frame[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
            bd = float(np.mean(cv2.absdiff(b, prev_b)))/255.0 if prev_b is not None else 0.0
            prev_b = b
            k = cv2.cvtColor(frame[ky1:ky2, kx1:kx2], cv2.COLOR_BGR2GRAY)
            kd = float(np.mean(cv2.absdiff(k, prev_k)))/255.0 if prev_k is not None else 0.0
            prev_k = k
            times.append(idx / fps)
            visual.append(min(1.5, hit_spike*9.5 + bd*2.8 + kd*1.8))
        idx += 1
    cap.release()

    score = np.convolve(np.asarray(visual, dtype=np.float32), [0.2, 0.6, 0.2], mode="same")
    pos = score[score > 0.015]
    thresh = float(np.percentile(pos, 60)) if pos.size else 0.05
    rad = max(1, int(round(actual_fps * 0.25)))
    peaks = [(float(times[i]), float(score[i])) for i in range(1, len(score)-1)
             if score[i] >= thresh and score[i] >= np.max(score[max(0,i-rad):min(len(score),i+rad+1)])]
    peaks.sort(key=lambda x: x[1], reverse=True)
    selected = []
    for t, s in peaks:
        if all(abs(t - ot) >= CONFIG["min_gap_sec"] for ot, _ in selected):
            selected.append((t, s))
        if len(selected) >= target_clips: break
    selected.sort()

    clips = []
    for hit_t, _ in selected:
        st = max(0.0, hit_t - CONFIG["pre_shot_sec"])
        en = min(info["duration"], hit_t + CONFIG["post_shot_sec"])
        if clips and st < clips[-1][1] + 0.05: st = clips[-1][1] + 0.05
        if en - st >= 1.05: clips.append((st, en, hit_t))
    return clips

@click.command()
@click.option("-i", "--input", "input_video", required=True)
@click.option("-o", "--output", "output_video", required=True)
@click.option("--max-clips", default=24)
def main(input_video, output_video, max_clips):
    src = Path(input_video).resolve()
    out = Path(output_video).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(src)
    clips = detect_enemy_drops(src, info, target_clips=max_clips)
    print(f"Detected {len(clips)} drops. Rendering on Cloud CPU...")

    tmp = Path(tempfile.mkdtemp(prefix="cloud_pubg_"))
    try:
        chunks = []
        pts_slow = 1.0 / CONFIG["slowmo_factor"]
        tfps = CONFIG["target_fps"]
        for i, (st, en, hit_t) in enumerate(clips, 1):
            c_path = tmp / f"c_{i:02d}.mp4"
            slow_st = max(0.15, (hit_t - st) - 0.10)
            slow_en = min((en - st) - 0.05, slow_st + CONFIG["slowmo_window_sec"])
            end_t = en - st
            vf = (
                f"[0:v]trim=start=0:end={slow_st:.4f},setpts=PTS-STARTPTS,"
                f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps={tfps},setsar=1[v0];"
                f"[0:v]trim=start={slow_st:.4f}:end={slow_en:.4f},setpts={pts_slow:.4f}*(PTS-STARTPTS),"
                f"minterpolate=fps={tfps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[v1];"
                f"[0:v]trim=start={slow_en:.4f}:end={end_t:.4f},setpts=PTS-STARTPTS,"
                f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps={tfps},setsar=1[v2];"
                f"[v0][v1][v2]concat=n=3:v=1:a=0,format=yuv420p[vout]"
            )
            run_checked([
                "ffmpeg", "-hide_banner", "-y", "-ss", f"{st:.4f}", "-t", f"{end_t+0.3:.4f}", "-i", str(src),
                "-an", "-filter_complex", vf, "-map", "[vout]",
                "-c:v", "libx264", "-threads", "0", "-preset", "veryfast", "-crf", "18", "-r", str(tfps),
                str(c_path)
            ])
            chunks.append(c_path)
            print(f"  Rendered {i}/{len(clips)}")

        lst = tmp / "list.txt"
        lst.write_text("\n".join(f"file '{c}'" for c in chunks), encoding="utf-8")
        merged = tmp / "merged.mp4"
        run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
        dur = probe_video(merged)["duration"]
        if info["has_audio"]:
            run_checked([
                "ffmpeg", "-hide_banner", "-y", "-i", str(merged), "-stream_loop", "-1", "-i", str(src),
                "-filter_complex", f"[1:a]atrim=start=0:end={dur:.4f},asetpts=PTS-STARTPTS,afade=t=out:st={max(0,dur-1.2):.4f}:d=1.2[a]",
                "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                "-movflags", "+faststart", str(out)
            ])
        else:
            shutil.copy2(merged, out)
        print(f"CLOUD DONE: {out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
