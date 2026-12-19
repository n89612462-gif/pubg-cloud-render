#!/usr/bin/env python3
from __future__ import annotations
import json, math, os, shutil, tempfile, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import click

# Heavy deps (cv2/numpy/soundfile/scipy) are lazy-imported only in plan stage.

CONFIG = {
    "scan_fps": 20.0,
    "min_gap_sec": 3.5,
    "slowmo_window_sec": 0.85,
    "target_fps": 90,
    "min_beat_gap": 1.8,
    "max_anchors": 22,
    "max_calm_stretch": 1.50,
    "max_calm_speedup": 3.00,
    "max_chunk_out_sec": 8.0,
}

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


def estimate_segment_cost(seg: dict) -> float:
    out_len = max(0.0, float(seg["ae"]) - float(seg["as"]))
    return out_len * (4.5 if seg.get("is_slow") else 1.0)


def assign_segments_lpt(segments: list[dict], num_workers: int) -> dict[int, list[int]]:
    """Assign 1-based segment indices across workers using LPT bin packing."""
    num_workers = max(1, int(num_workers))
    scored = [(estimate_segment_cost(seg), idx) for idx, seg in enumerate(segments, 1)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    loads = [0.0] * num_workers
    buckets = {w: [] for w in range(num_workers)}
    for cost, idx in scored:
        w = min(range(num_workers), key=lambda k: (loads[k], k))
        buckets[w].append(idx)
        loads[w] += cost
    for w in buckets:
        buckets[w].sort()
    return buckets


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


def detect_music_beats(wav_path: Path) -> list[tuple[float, float]]:
    """Return full pool of (time_sec, normalized_onset_strength) beats sorted by time."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    sos = signal.butter(4, 180, btype="lowpass", fs=sr, output="sos")
    bass = signal.sosfiltfilt(sos, audio)
    hop = int(sr * 0.02)
    n_frames = len(bass) // hop
    if n_frames < 10:
        return []
    env = np.sqrt(np.mean(bass[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    env = np.convolve(env, np.ones(5) / 5.0, mode="same")
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    max_onset = float(np.max(onset)) or 1.0
    norm_onset = onset / max_onset
    thresh = float(np.percentile(norm_onset, 65))
    min_dist = max(1, int(CONFIG["min_beat_gap"] / 0.02))
    peaks, _ = signal.find_peaks(norm_onset, height=thresh, distance=min_dist)
    total_dur = len(audio) / sr
    return [
        (float(p * 0.02), float(norm_onset[p]))
        for p in peaks
        if 2.0 <= p * 0.02 <= total_dur - 2.0
    ]


def detect_video_anchors(video_path: Path, info: dict, max_anchors: int) -> list[float]:
    import cv2
    import numpy as np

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


def _append_calm_chunked(segments: list[dict], vs: float, ve: float, as_: float, ae: float, max_out: float):
    in_len = ve - vs
    out_len = ae - as_
    if in_len <= 0.05 or out_len <= 0.05:
        return
    chunks = max(1, int(math.ceil(out_len / max_out)))
    for j in range(chunks):
        t0, t1 = j / chunks, (j + 1) / chunks
        segments.append({
            "vs": vs + in_len * t0,
            "ve": vs + in_len * t1,
            "as": as_ + out_len * t0,
            "ae": as_ + out_len * t1,
            "is_slow": False,
        })


def build_continuous_segments(
    v_dur: float,
    a_dur: float,
    v_anchors: list[float],
    a_beats: list[tuple[float, float]],
) -> tuple[list[dict], dict]:
    """Match video anchors monotonically to strong beats with strict speed-ratio bounds."""
    sw = CONFIG["slowmo_window_sec"]
    max_stretch = CONFIG["max_calm_stretch"]
    max_speedup = CONFIG["max_calm_speedup"]
    max_out = CONFIG["max_chunk_out_sec"]

    norm_beats: list[tuple[float, float]] = [
        (float(b[0]), float(b[1])) if isinstance(b, (tuple, list)) else (float(b), 0.5)
        for b in a_beats
    ]

    used_beats: set[int] = set()
    segments: list[dict] = []
    prev_v, prev_a = 0.0, 0.0
    matched_hits = 0

    for vt in sorted(v_anchors):
        if vt <= prev_v + 0.8 or vt >= v_dur - 0.5:
            continue
        v_s = max(prev_v + 0.25, vt - sw * 0.45)
        v_e = min(v_dur - 0.15, vt + sw * 0.55)
        if v_e - v_s < 0.25:
            continue

        slow_out = (v_e - v_s) * 2.15
        dv = v_s - prev_v
        min_as = prev_a + max(0.20, dv / max_speedup)
        max_as = prev_a + max(0.30, dv * max_stretch)
        min_bt = min_as + slow_out * 0.40
        max_bt = min(a_dur - slow_out * 0.60 - 0.25, max_as + slow_out * 0.40)
        if max_bt < min_bt:
            continue

        target_bt = prev_a + dv + slow_out * 0.40
        window_span = max(0.5, max_bt - min_bt)
        best_i, best_score = None, -1e9
        for i, (bt, strength) in enumerate(norm_beats):
            if i in used_beats or bt < min_bt or bt > max_bt:
                continue
            dist_norm = abs(bt - target_bt) / window_span
            score = strength * 0.65 - dist_norm * 0.35
            if score > best_score:
                best_score = score
                best_i = i

        if best_i is None:
            continue

        bt = norm_beats[best_i][0]
        a_s = max(prev_a + 0.20, bt - slow_out * 0.40)
        a_e = min(a_dur - 0.25, a_s + slow_out)
        if a_e - a_s < slow_out * 0.80:
            continue
        if (a_s - prev_a) / max(dv, 1e-4) > max_stretch + 0.05:
            continue

        used_beats.add(best_i)
        _append_calm_chunked(segments, prev_v, v_s, prev_a, a_s, max_out)
        segments.append({"vs": v_s, "ve": v_e, "as": a_s, "ae": a_e, "is_slow": True})
        prev_v, prev_a = v_e, a_e
        matched_hits += 1

    # Tail clamping: never freeze-frame video to fill leftover music duration
    v_rem = max(0.0, v_dur - prev_v)
    a_rem = max(0.0, a_dur - prev_a)
    if v_rem > 0.05 and a_rem > 0.05:
        tail_a = min(a_rem, v_rem * max_stretch)
        tail_v = min(v_rem, tail_a * max_speedup)
        _append_calm_chunked(segments, prev_v, prev_v + tail_v, prev_a, prev_a + tail_a, max_out)

    calm_ratios = [
        (s["ae"] - s["as"]) / max(s["ve"] - s["vs"], 1e-4)
        for s in segments
        if not s["is_slow"] and (s["ae"] - s["as"]) > 0.5
    ]
    effective_a_dur = segments[-1]["ae"] if segments else min(v_dur, a_dur)
    meta = {
        "effective_a_dur": round(effective_a_dur, 4),
        "matched_hits": matched_hits,
        "max_calm_stretch": round(max(calm_ratios), 3) if calm_ratios else 1.0,
        "min_calm_ratio": round(min(calm_ratios), 3) if calm_ratios else 1.0,
        "total_out_dur": round(sum(s["ae"] - s["as"] for s in segments), 3),
    }

    # Fail-fast guardrail against runaway stretch bugs
    for idx, s in enumerate(segments, 1):
        out_l = s["ae"] - s["as"]
        ratio = out_l / max(s["ve"] - s["vs"], 1e-4)
        if not s["is_slow"] and out_l > 1.0 and ratio > max_stretch + 0.15:
            raise RuntimeError(f"Plan guardrail failed: CALM seg_{idx:03d} ratio={ratio:.2f}x (out={out_l:.2f}s)")

    return segments, meta


def render_segment(args):
    idx, total, src, out_dir, seg, tfps = args
    vs, ve, as_, ae, is_slow = seg["vs"], seg["ve"], seg["as"], seg["ae"], seg["is_slow"]
    in_len = ve - vs
    out_len = ae - as_
    pts_factor = out_len / max(in_len, 1e-4)
    c_path = out_dir / f"seg_{idx:03d}.mp4"

    scale_pad = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,"
    )
    if is_slow:
        interp = f"minterpolate=fps={tfps}:mi_mode=mci:mc_mode=obmc:me_mode=bidir:scd=none,"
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
    return idx, c_path, f"  [{idx}/{total}] {tag} | {vs:.1f}->{ve:.1f}s (out {out_len:.2f}s, {pts_factor:.2f}x)"


def mux_final_audio(merged: Path, aud: Path, out: Path):
    merged_dur = probe_duration(merged)["duration"]
    af = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=1.2,"
        f"afade=t=out:st={max(0.0, merged_dur - 2.5):.4f}:d=2.5,"
        f"atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS"
    )
    run_checked([
        "ffmpeg", "-hide_banner", "-y", "-i", str(merged), "-i", str(aud),
        "-filter_complex", f"[1:a]{af}[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart", str(out)
    ])
    return merged_dur


@click.command()
@click.option("--stage", default="all", type=click.Choice(["all", "plan", "worker", "merge"]))
@click.option("-i", "--input", "input_video", required=False)
@click.option("-a", "--audio", "input_audio", required=False)
@click.option("-o", "--output", "output_video", required=False)
@click.option("--plan-file", default="plan.json")
@click.option("--segments-dir", default="segments")
@click.option("--worker-id", default=0, type=int)
@click.option("--num-workers", default=1, type=int)
@click.option("--max-clips", default=22, type=int)
@click.option("--workers", default=0, type=int)
def main(stage, input_video, input_audio, output_video, plan_file, segments_dir, worker_id, num_workers, max_clips, workers):
    t0 = time.time()
    tfps = CONFIG["target_fps"]

    if stage == "plan":
        src = Path(input_video).resolve()
        aud = Path(input_audio).resolve()
        v_info = probe_duration(src)
        a_info = probe_duration(aud)
        a_beats = detect_music_beats(aud)
        v_anchors = detect_video_anchors(src, v_info, max_anchors=max_clips)
        segments, meta = build_continuous_segments(v_info["duration"], a_info["duration"], v_anchors, a_beats)
        Path(plan_file).write_text(json.dumps({
            "v_dur": v_info["duration"],
            "a_dur": a_info["duration"],
            "effective_a_dur": meta["effective_a_dur"],
            "beat_pool": len(a_beats),
            "anchors": len(v_anchors),
            "matched_hits": meta["matched_hits"],
            "max_calm_stretch": meta["max_calm_stretch"],
            "min_calm_ratio": meta["min_calm_ratio"],
            "total_out_dur": meta["total_out_dur"],
            "segments": segments
        }, indent=2), encoding="utf-8")
        preview = assign_segments_lpt(segments, 6)
        dist = ", ".join(
            f"W{k}:{len(v)}({sum(estimate_segment_cost(segments[i-1]) for i in v):.0f}c)"
            for k, v in preview.items()
        )
        print(
            f"PLAN READY: {len(segments)} segments | hits={meta['matched_hits']}/{len(v_anchors)} "
            f"(beats={len(a_beats)}) | v={v_info['duration']:.1f}s a={a_info['duration']:.1f}s "
            f"out={meta['total_out_dur']:.1f}s | calm_ratio={meta['min_calm_ratio']:.2f}..{meta['max_calm_stretch']:.2f}x "
            f"| 6-node LPT: [{dist}] ({time.time()-t0:.1f}s)",
            flush=True
        )
        return

    if stage == "worker":
        src = Path(input_video).resolve()
        out_dir = Path(segments_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
        segments = plan["segments"]
        buckets = assign_segments_lpt(segments, num_workers)
        assigned_ids = set(buckets.get(worker_id, []))
        my_tasks = [
            (i, len(segments), src, out_dir, seg, tfps)
            for i, seg in enumerate(segments, 1)
            if i in assigned_ids
        ]
        if not my_tasks:
            print(f"WORKER {worker_id+1}/{num_workers} | No segments assigned — exiting cleanly.", flush=True)
            return
        n_threads = workers if workers > 0 else max(1, min(4, os.cpu_count() or 2))
        print(f"WORKER {worker_id+1}/{num_workers} | Assigned {len(my_tasks)}/{len(segments)} segments | Threads: {n_threads}", flush=True)
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(render_segment, t) for t in my_tasks]
            for fut in as_completed(futs):
                _, _, msg = fut.result()
                print(msg, flush=True)
        print(f"WORKER {worker_id+1} DONE in {time.time()-t0:.1f}s", flush=True)
        return

    if stage == "merge":
        aud = Path(input_audio).resolve()
        out = Path(output_video).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        seg_dir = Path(segments_dir).resolve()
        chunks = sorted(seg_dir.glob("seg_*.mp4"))
        if not chunks:
            raise RuntimeError(f"No segments found in {seg_dir}")
        lst = seg_dir / "list.txt"
        lst.write_text("\n".join(f"file '{c.resolve()}'" for c in chunks), encoding="utf-8")
        merged = seg_dir / "merged.mp4"
        run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
        merged_dur = mux_final_audio(merged, aud, out)
        print(f"MERGE DONE ({len(chunks)} chunks, {merged_dur:.2f}s) in {time.time()-t0:.1f}s -> {out}", flush=True)
        return

    # الوضع المحلي الموحد (all)
    src = Path(input_video).resolve()
    aud = Path(input_audio).resolve()
    out = Path(output_video).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    v_info = probe_duration(src)
    a_info = probe_duration(aud)
    a_beats = detect_music_beats(aud)
    v_anchors = detect_video_anchors(src, v_info, max_anchors=max_clips)
    segments, meta = build_continuous_segments(v_info["duration"], a_info["duration"], v_anchors, a_beats)
    print(f"LOCAL PLAN: {len(segments)} segments | hits={meta['matched_hits']} | out={meta['total_out_dur']:.1f}s", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="cloud_director_"))
    try:
        n_threads = workers if workers > 0 else max(1, min(4, os.cpu_count() or 2))
        tasks = [(i, len(segments), src, tmp, seg, tfps) for i, seg in enumerate(segments, 1)]
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            for fut in as_completed([pool.submit(render_segment, t) for t in tasks]):
                print(fut.result()[2], flush=True)
        chunks = sorted(tmp.glob("seg_*.mp4"))
        lst = tmp / "list.txt"
        lst.write_text("\n".join(f"file '{c}'" for c in chunks), encoding="utf-8")
        merged = tmp / "merged.mp4"
        run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
        merged_dur = mux_final_audio(merged, aud, out)
        print(f"DIRECTOR'S CUT DONE ({merged_dur:.2f}s) in {time.time()-t0:.1f}s -> {out}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
