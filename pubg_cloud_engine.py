#!/usr/bin/env python3
"""PUBG Director v2: Audio-Visual Fusion, Beat Hierarchy, Game-Audio Ducking, 6-Node LPT."""
from __future__ import annotations
import json, math, os, re, shutil, tempfile, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import click

# Heavy deps (cv2/numpy/soundfile/scipy) are lazy-imported only in plan stage.

SAMPLE_RATE = 48000

CONFIG = {
    "scan_fps": 20.0,
    "min_gap_sec": 3.5,
    "slowmo_window_sec": 0.90,
    "target_fps": 90,
    "min_beat_gap": 1.8,
    "max_anchors": 22,
    "max_calm_stretch": 1.50,
    "max_calm_speedup": 3.00,
    "max_chunk_out_sec": 8.0,
    "tier3_max_count": 6,
    "tier3_min_spacing_sec": 10.0,
    "hitstop_sec": 0.0444,
    "target_lufs": -14.0,
    "target_tp": -1.5,
    "target_lra": 11.0,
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

TIER_AUDIO_GAIN = {0: 0.24, 1: 0.38, 2: 0.65, 3: 1.10}
TIER_SLOW_FACTOR = {1: 1.00, 2: 1.38, 3: 2.15}
TIER_LPT_WEIGHT = {0: 1.0, 1: 1.0, 2: 1.8, 3: 5.0}


def estimate_segment_cost(seg: dict) -> float:
    out_len = max(0.0, float(seg["ae"]) - float(seg["as"]))
    tier = int(seg.get("tier", 3 if seg.get("is_slow") else 0))
    return out_len * TIER_LPT_WEIGHT.get(tier, 1.0)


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
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if p.returncode:
        raise RuntimeError((p.stderr or "")[-4000:])
    return p


def probe_media(path: Path) -> dict:
    data = json.loads(run_checked([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ]).stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(data.get("format", {}).get("duration") or (v.get("duration") if v else 0.0) or 0.0)
    fps = 60.0
    if v:
        rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "60/1"
        num, den = map(float, rate.split("/")) if "/" in rate else (float(rate), 1.0)
        fps = num / max(den, 1e-6)
    return {
        "duration": dur,
        "fps": fps,
        "has_audio": a is not None,
        "audio_sr": int(a.get("sample_rate") or 0) if a else 0,
        "audio_ch": int(a.get("channels") or 0) if a else 0,
    }


def _slowmo_game_filter(speed: float, atempo: str) -> str:
    """Reduce metallic hiss/artifacts during deep slow-mo without muting 1.0x impacts."""
    if speed < 0.75:
        ratio = max(0.0, min(1.0, (speed - 0.20) / 0.55))
        lp_hz = int(3800 + ratio * 6700)          # 3800Hz -> 10500Hz
        gain_mult = 0.35 + ratio * 0.55         # 0.35x -> 0.90x
        hp_hz = 105
        return (
            f"highpass=f={hp_hz},lowpass=f={lp_hz},{atempo},"
            f"volume={gain_mult:.3f},afade=t=in:d=0.04,afade=t=out:d=0.04,"
        )
    return f"highpass=f=75,lowpass=f=12500,{atempo},"


def _atempo_chain(speed: float) -> list[str]:
    s = max(0.25, min(4.0, float(speed)))
    filters = []
    while s < 0.5:
        filters.append("atempo=0.5")
        s /= 0.5
    while s > 2.0:
        filters.append("atempo=2.0")
        s /= 2.0
    filters.append(f"atempo={s:.5f}")
    return filters


def _interpolation_filter(tier: int, tfps: int, interp_mode: str) -> str:
    """Plugin-ready interpolation hook (obmc | blend | rife)."""
    if tier == 3:
        if interp_mode == "rife" and shutil.which("rife-ncnn-vulkan"):
            # Reserved external GPU hook when a RIFE runner is mounted.
            return f"minterpolate=fps={tfps}:mi_mode=mci:mc_mode=obmc:me_mode=bidir:scd=none"
        if interp_mode == "blend":
            return f"minterpolate=fps={tfps}:mi_mode=blend:scd=none"
        if interp_mode == "none":
            return f"fps={tfps}"
        return f"minterpolate=fps={tfps}:mi_mode=mci:mc_mode=obmc:me_mode=bidir:scd=none"
    if tier == 2:
        if interp_mode == "none":
            return f"fps={tfps}"
        return f"minterpolate=fps={tfps}:mi_mode=blend:scd=none"
    return f"fps={tfps}"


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
    hop = max(1, int(sr * 0.02))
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


def extract_game_audio_impact(video_path: Path, has_audio: bool):
    """Extract normalized 20Hz transient score from PUBG impact band (1.2-5 kHz)."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    if not has_audio:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    tmp_wav = Path(tempfile.mkdtemp(prefix="g_aud_")) / "game_22k.wav"
    try:
        p = subprocess.run([
            "ffmpeg", "-hide_banner", "-y", "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "22050", "-f", "wav", str(tmp_wav)
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        if p.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size < 1024:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        audio, sr = sf.read(str(tmp_wav))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if len(audio) < sr:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        # Bandpass captures crisp gunshots, headshot metallic ping, and kill cues.
        sos_hit = signal.butter(4, [1200, 5000], btype="bandpass", fs=sr, output="sos")
        hit_sig = signal.sosfiltfilt(sos_hit, audio)
        sos_body = signal.butter(4, 220, btype="highpass", fs=sr, output="sos")
        body_sig = signal.sosfiltfilt(sos_body, audio)

        hop = max(1, int(sr * 0.05))  # 20Hz timeline matching visual scan
        n_frames = len(audio) // hop
        if n_frames < 5:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        hit_rms = np.sqrt(np.mean(hit_sig[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
        body_rms = np.sqrt(np.mean(body_sig[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
        hit_onset = np.maximum(0.0, np.diff(hit_rms, prepend=hit_rms[0]))
        body_onset = np.maximum(0.0, np.diff(body_rms, prepend=body_rms[0]))

        raw = hit_onset * 0.65 + body_onset * 0.35
        smooth = np.convolve(raw, [0.25, 0.5, 0.25], mode="same")
        p99 = float(np.percentile(smooth, 99)) if smooth.size else 1.0
        scale = p99 if p99 > 1e-6 else (float(np.max(smooth)) or 1.0)
        norm = np.clip(smooth / scale, 0.0, 1.35).astype(np.float32)
        times = (np.arange(n_frames, dtype=np.float32) * 0.05)
        return times, norm
    finally:
        shutil.rmtree(tmp_wav.parent, ignore_errors=True)


def detect_video_anchors(video_path: Path, info: dict, max_anchors: int) -> list[dict]:
    """Fuse OpenCV visual hit/killfeed signals with game audio impact transients."""
    import cv2
    import numpy as np

    fps = info["fps"]
    dur = info["duration"]
    a_times, a_scores = extract_game_audio_impact(video_path, info.get("has_audio", False))
    has_a_curve = a_scores.size > 0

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
            visual.append(hit_spike * 9.5 + bd * 2.8 + kd * 1.8)
        idx += 1
    cap.release()

    if not visual:
        return []

    v_arr = np.convolve(np.asarray(visual, dtype=np.float32), [0.2, 0.6, 0.2], mode="same")
    vp99 = float(np.percentile(v_arr, 99)) if v_arr.size else 1.0
    v_norm = np.clip(v_arr / (vp99 if vp99 > 1e-4 else 1.0), 0.0, 1.35)

    fused = np.empty_like(v_norm)
    a_matched = np.zeros_like(v_norm)
    if has_a_curve:
        for i, t in enumerate(times):
            lo = int(np.searchsorted(a_times, t - 0.25))
            hi = int(np.searchsorted(a_times, t + 0.25, side="right"))
            ap = float(np.max(a_scores[lo:hi])) if hi > lo else 0.0
            a_matched[i] = ap
            base = float(v_norm[i]) * 0.58 + ap * 0.42
            # Dual-modal confirmation bonus suppresses false red-sky / scope hits.
            if v_norm[i] >= 0.30 and ap >= 0.30:
                base *= 1.25
            fused[i] = min(1.5, base)
    else:
        fused = v_norm

    pos = fused[fused > 0.05]
    thresh = float(np.percentile(pos, 60)) if pos.size else 0.15
    rad = max(1, int(round(actual_fps * 0.25)))
    peaks = [
        (float(times[i]), float(fused[i]), float(v_norm[i]), float(a_matched[i]))
        for i in range(1, len(fused) - 1)
        if fused[i] >= thresh and fused[i] >= np.max(fused[max(0, i - rad):min(len(fused), i + rad + 1)])
    ]
    peaks.sort(key=lambda x: x[1], reverse=True)
    selected = []
    for t, fs, vs, ac in peaks:
        if 2.0 <= t <= dur - 2.0 and all(abs(t - x["t"]) >= CONFIG["min_gap_sec"] for x in selected):
            selected.append({"t": round(t, 3), "score": round(fs, 3), "v_score": round(vs, 3), "a_score": round(ac, 3)})
        if len(selected) >= max_anchors:
            break
    selected.sort(key=lambda x: x["t"])
    return selected


def assign_anchor_tiers(anchors: list[dict]) -> list[dict]:
    """Assign dramatic beat hierarchy: Tier 3 (Clutch), Tier 2 (Elim), Tier 1 (Build-up)."""
    if not anchors:
        return []
    items = [dict(a) if isinstance(a, dict) else {"t": float(a), "score": 0.5} for a in anchors]
    ranked = sorted(range(len(items)), key=lambda i: -float(items[i].get("score", 0.5)))

    tier3_cap = max(1, min(CONFIG["tier3_max_count"], int(round(len(items) * 0.30))))
    tier2_cap = max(1, int(round(len(items) * 0.40)))
    min_t3_gap = CONFIG["tier3_min_spacing_sec"]

    t3_times: list[float] = []
    t2_count = 0
    for idx in ranked:
        t = float(items[idx]["t"])
        if len(t3_times) < tier3_cap and all(abs(t - ot) >= min_t3_gap for ot in t3_times):
            items[idx]["tier"] = 3
            t3_times.append(t)
        elif t2_count < tier2_cap:
            items[idx]["tier"] = 2
            t2_count += 1
        else:
            items[idx]["tier"] = 1

    items.sort(key=lambda x: x["t"])
    return items


def _append_calm_chunked(segments: list[dict], vs: float, ve: float, as_: float, ae: float, max_out: float):
    in_len = ve - vs
    out_len = ae - as_
    if in_len <= 0.05 or out_len <= 0.05:
        return
    chunks = max(1, int(math.ceil(out_len / max_out)))
    for j in range(chunks):
        t0, t1 = j / chunks, (j + 1) / chunks
        segments.append({
            "vs": round(vs + in_len * t0, 4),
            "ve": round(vs + in_len * t1, 4),
            "as": round(as_ + out_len * t0, 4),
            "ae": round(as_ + out_len * t1, 4),
            "tier": 0,
            "is_slow": False,
            "peak_rel": 0.5,
            "score": 0.0,
        })


def build_continuous_segments(
    v_dur: float,
    a_dur: float,
    v_anchors: list,
    a_beats: list,
) -> tuple[list[dict], dict]:
    """Match tiered anchors monotonically to strong beats with strict speed-ratio bounds."""
    sw = CONFIG["slowmo_window_sec"]
    max_stretch = CONFIG["max_calm_stretch"]
    max_speedup = CONFIG["max_calm_speedup"]
    max_out = CONFIG["max_chunk_out_sec"]

    norm_beats: list[tuple[float, float]] = [
        (float(b[0]), float(b[1])) if isinstance(b, (tuple, list)) else (float(b), 0.5)
        for b in a_beats
    ]
    tiered_anchors = assign_anchor_tiers(v_anchors)

    used_beats: set[int] = set()
    segments: list[dict] = []
    prev_v, prev_a = 0.0, 0.0
    tier_counts = {1: 0, 2: 0, 3: 0}

    for anc in tiered_anchors:
        vt = float(anc["t"])
        tier = int(anc.get("tier", 1))
        a_score = float(anc.get("score", 0.5))
        if vt <= prev_v + 0.8 or vt >= v_dur - 0.5:
            continue

        win = sw * (1.10 if tier == 3 else (0.95 if tier == 2 else 0.80))
        v_s = max(prev_v + 0.25, vt - win * 0.40)
        v_e = min(v_dur - 0.15, vt + win * 0.60)
        if v_e - v_s < 0.30:
            continue

        peak_rel = max(0.25, min(0.68, (vt - v_s) / max(v_e - v_s, 1e-4)))
        slow_out = (v_e - v_s) * TIER_SLOW_FACTOR.get(tier, 1.0)
        dv = v_s - prev_v
        min_as = prev_a + max(0.20, dv / max_speedup)
        max_as = prev_a + max(0.30, dv * max_stretch)
        min_bt = min_as + slow_out * peak_rel
        max_bt = min(a_dur - slow_out * (1.0 - peak_rel) - 0.25, max_as + slow_out * peak_rel)
        if max_bt < min_bt:
            continue

        target_bt = prev_a + dv + slow_out * peak_rel
        window_span = max(0.5, max_bt - min_bt)
        best_i, best_score = None, -1e9
        for i, (bt, strength) in enumerate(norm_beats):
            if i in used_beats or bt < min_bt or bt > max_bt:
                continue
            dist_norm = abs(bt - target_bt) / window_span
            score = strength * (0.75 if tier == 3 else 0.60) - dist_norm * 0.35
            if score > best_score:
                best_score = score
                best_i = i

        if best_i is None:
            continue

        bt = norm_beats[best_i][0]
        a_s = max(prev_a + 0.20, bt - slow_out * peak_rel)
        a_e = min(a_dur - 0.25, a_s + slow_out)
        if a_e - a_s < slow_out * 0.80:
            continue
        if (a_s - prev_a) / max(dv, 1e-4) > max_stretch + 0.05:
            continue

        used_beats.add(best_i)
        _append_calm_chunked(segments, prev_v, v_s, prev_a, a_s, max_out)
        segments.append({
            "vs": round(v_s, 4),
            "ve": round(v_e, 4),
            "as": round(a_s, 4),
            "ae": round(a_e, 4),
            "tier": tier,
            "is_slow": (tier == 3),
            "peak_rel": round(peak_rel, 3),
            "score": round(a_score, 3),
        })
        prev_v, prev_a = v_e, a_e
        tier_counts[tier] += 1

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
        if s["tier"] == 0 and (s["ae"] - s["as"]) > 0.5
    ]
    effective_a_dur = segments[-1]["ae"] if segments else min(v_dur, a_dur)
    meta = {
        "effective_a_dur": round(effective_a_dur, 4),
        "matched_hits": sum(tier_counts.values()),
        "tiers": tier_counts,
        "max_calm_stretch": round(max(calm_ratios), 3) if calm_ratios else 1.0,
        "min_calm_ratio": round(min(calm_ratios), 3) if calm_ratios else 1.0,
        "total_out_dur": round(sum(s["ae"] - s["as"] for s in segments), 3),
    }

    for idx, s in enumerate(segments, 1):
        out_l = s["ae"] - s["as"]
        ratio = out_l / max(s["ve"] - s["vs"], 1e-4)
        if s["tier"] == 0 and out_l > 1.0 and ratio > max_stretch + 0.15:
            raise RuntimeError(f"Plan guardrail failed: CALM seg_{idx:03d} ratio={ratio:.2f}x (out={out_l:.2f}s)")

    return segments, meta


def render_segment(args):
    idx, total, src, out_dir, seg, tfps, crf, has_audio, interp_mode = args
    vs, ve, as_, ae = seg["vs"], seg["ve"], seg["as"], seg["ae"]
    tier = int(seg.get("tier", 3 if seg.get("is_slow") else 0))
    peak_rel = max(0.25, min(0.68, float(seg.get("peak_rel", 0.45))))
    in_len = max(0.05, ve - vs)
    out_len = max(0.05, ae - as_)
    pts_factor = out_len / in_len
    c_path = out_dir / f"seg_{idx:03d}.mp4"
    a_path = out_dir / f"seg_{idx:03d}.wav"

    scale_pad = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black"
    )

    if tier == 3 and out_len >= 1.2 and in_len >= 0.45:
        hitstop = CONFIG["hitstop_sec"]
        in_pre = in_len * peak_rel
        in_post = in_len - in_pre
        out_pre = max(0.14, min(out_len * 0.30, in_pre * 0.85))
        out_post = max(0.25, out_len - out_pre - hitstop)
        # Re-balance strictly to hit exact out_len
        hitstop = max(0.0, out_len - out_pre - out_post)
        pre_factor = out_pre / max(in_pre, 1e-4)
        post_factor = out_post / max(in_post, 1e-4)
        interp_post = _interpolation_filter(3, tfps, interp_mode)
        tpad_part = f",tpad=stop_mode=clone:stop_duration={hitstop:.4f}" if hitstop > 0.005 else ""
        fc = (
            f"[0:v]trim=0:{in_pre:.4f},setpts={pre_factor:.5f}*(PTS-STARTPTS),"
            f"{scale_pad},fps={tfps}{tpad_part},"
            f"trim=0:{out_pre + hitstop:.4f},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[vpre];"
            f"[0:v]trim={in_pre:.4f}:{in_len:.4f},setpts={post_factor:.5f}*(PTS-STARTPTS),"
            f"{scale_pad},{interp_post},"
            f"trim=0:{out_post:.4f},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[vpost];"
            f"[vpre][vpost]concat=n=2:v=1:a=0,{CINEMATIC_GRADE_ACTION},"
            f"eq=brightness='0.06*max(0,1-abs(t-{out_pre:.4f})/0.12)':eval=frame,"
            f"setsar=1,format=yuv420p[vout]"
        )
        run_checked([
            "ffmpeg", "-hide_banner", "-y",
            "-ss", f"{vs:.4f}", "-t", f"{in_len:.4f}", "-i", str(src),
            "-filter_complex", fc, "-map", "[vout]", "-an",
            "-t", f"{out_len:.4f}", "-fps_mode", "cfr", "-r", str(tfps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            str(c_path)
        ])
        tag = "T3-CLUTCH"
    elif tier == 2:
        interp = _interpolation_filter(2, tfps, interp_mode)
        vf = (
            f"setpts={pts_factor:.5f}*(PTS-STARTPTS),"
            f"{scale_pad},scale=1996:1123,crop=1920:1080,"
            f"{interp},{CINEMATIC_GRADE_ACTION},setsar=1,format=yuv420p"
        )
        run_checked([
            "ffmpeg", "-hide_banner", "-y",
            "-ss", f"{vs:.4f}", "-t", f"{in_len:.4f}", "-i", str(src),
            "-an", "-vf", vf,
            "-t", f"{out_len:.4f}", "-fps_mode", "cfr", "-r", str(tfps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            str(c_path)
        ])
        tag = "T2-ELIM"
    else:
        grade = CINEMATIC_GRADE_ACTION if tier == 1 else CINEMATIC_GRADE_CALM
        vf = (
            f"setpts={pts_factor:.5f}*(PTS-STARTPTS),"
            f"{scale_pad},fps={tfps},{grade},setsar=1,format=yuv420p"
        )
        run_checked([
            "ffmpeg", "-hide_banner", "-y",
            "-ss", f"{vs:.4f}", "-t", f"{in_len:.4f}", "-i", str(src),
            "-an", "-vf", vf,
            "-t", f"{out_len:.4f}", "-fps_mode", "cfr", "-r", str(tfps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            str(c_path)
        ])
        tag = "T1-BEAT" if tier == 1 else "CALM"

    if has_audio:
        actual_v_dur = probe_media(c_path)["duration"] or out_len
        speed = in_len / max(actual_v_dur, 1e-4)
        gain = TIER_AUDIO_GAIN.get(tier, 0.24)
        out_samples = max(1, int(round(actual_v_dur * SAMPLE_RATE)))
        atempo = ",".join(_atempo_chain(speed))
        fade_out_st = max(0.0, actual_v_dur - 0.015)
        lim = ",alimiter=limit=0.92:level=disabled" if tier == 3 else ""
        af = (
            f"{_slowmo_game_filter(speed, atempo)}"
            f"volume={gain:.3f}{lim},"
            f"afade=t=in:st=0:d=0.012,afade=t=out:st={fade_out_st:.4f}:d=0.015,"
            f"aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
            f"apad,atrim=end_sample={out_samples},asetpts=PTS-STARTPTS"
        )
        run_checked([
            "ffmpeg", "-hide_banner", "-y",
            "-ss", f"{vs:.4f}", "-t", f"{in_len:.4f}", "-i", str(src),
            "-vn", "-af", af,
            "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2",
            str(a_path)
        ])

    return idx, c_path, f"  [{idx}/{total}] {tag} | {vs:.1f}->{ve:.1f}s (out {out_len:.2f}s, {pts_factor:.2f}x)"


def _run_two_pass_loudnorm(premix_wav: Path, norm_wav: Path, merged_dur: float):
    I, TP, LRA = CONFIG["target_lufs"], CONFIG["target_tp"], CONFIG["target_lra"]
    p1 = subprocess.run([
        "ffmpeg", "-hide_banner", "-i", str(premix_wav),
        "-af", f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json",
        "-f", "null", "-"
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")

    params = None
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr)
    if m:
        try:
            j = json.loads(m[-1])
            vals = [float(j[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")]
            if all(math.isfinite(v) for v in vals):
                params = j
        except Exception:
            params = None

    if params:
        ln = (
            f"loudnorm=I={I}:TP={TP}:LRA={LRA}"
            f":measured_I={params['input_i']}"
            f":measured_TP={params['input_tp']}"
            f":measured_LRA={params['input_lra']}"
            f":measured_thresh={params['input_thresh']}"
            f":offset={params['target_offset']}"
            f":linear=true"
        )
        mode_tag = "2-pass"
    else:
        ln = f"loudnorm=I={I}:TP={TP}:LRA={LRA}"
        mode_tag = "1-pass-fallback"

    run_checked([
        "ffmpeg", "-hide_banner", "-y", "-i", str(premix_wav),
        "-af", f"{ln},aresample={SAMPLE_RATE},apad,atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS",
        "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2",
        str(norm_wav)
    ])
    return mode_tag


def mux_final_audio(merged: Path, aud: Path, out: Path, game_wav: Path | None = None, game_gain: float = 1.0):
    merged_dur = probe_media(merged)["duration"]
    fade_out_st = max(0.0, merged_dur - 2.2)
    tmp_dir = Path(tempfile.mkdtemp(prefix="mux_v2_"))
    try:
        premix_wav = tmp_dir / "premix.wav"
        norm_wav = tmp_dir / "norm.wav"

        if game_wav and game_wav.is_file() and game_gain > 0.0:
            fc = (
                f"[0:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
                f"apad,atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS[mus];"
                f"[1:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
                f"apad,atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS,"
                f"volume={game_gain:.3f},asplit=2[g_raw][g_mix];"
                f"[g_raw]highpass=f=220,lowpass=f=5000[g_sc];"
                f"[mus][g_sc]sidechaincompress=threshold=0.08:ratio=4.5:attack=15:release=220:knee=4[mus_d];"
                f"[mus_d][g_mix]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95:level=disabled,"
                f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.4f}:d=2.2[out]"
            )
            run_checked([
                "ffmpeg", "-hide_banner", "-y", "-i", str(aud), "-i", str(game_wav),
                "-filter_complex", fc, "-map", "[out]",
                "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2",
                str(premix_wav)
            ])
            mix_mode = f"music+game(duck,g={game_gain:.2f})"
        else:
            af = (
                f"aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
                f"apad,atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.4f}:d=2.2"
            )
            run_checked([
                "ffmpeg", "-hide_banner", "-y", "-i", str(aud),
                "-af", af,
                "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2",
                str(premix_wav)
            ])
            mix_mode = "music-only"

        ln_mode = _run_two_pass_loudnorm(premix_wav, norm_wav, merged_dur)

        run_checked([
            "ffmpeg", "-hide_banner", "-y", "-i", str(merged), "-i", str(norm_wav),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", str(SAMPLE_RATE), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out)
        ])
        return merged_dur, f"{mix_mode}, {ln_mode}, {SAMPLE_RATE}Hz"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _concat_game_wavs(seg_dir: Path, video_chunks: list[Path]) -> Path | None:
    wav_chunks = [c.with_suffix(".wav") for c in video_chunks]
    if not all(w.is_file() for w in wav_chunks):
        if any(w.is_file() for w in wav_chunks):
            print("WARN: Partial seg_*.wav detected — falling back to music-only to keep A/V safe.", flush=True)
        return None
    w_list = seg_dir / "wav_list.txt"
    w_list.write_text("\n".join(f"file '{w.resolve()}'" for w in wav_chunks), encoding="utf-8")
    game_wav = seg_dir / "game_merged.wav"
    run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(w_list), "-c", "copy", str(game_wav)])
    return game_wav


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
@click.option("--crf", default=20, type=int)
@click.option("--game-gain", default=1.0, type=float)
@click.option("--interp", "interp_mode", default="obmc", type=click.Choice(["obmc", "blend", "rife", "none"]))
def main(stage, input_video, input_audio, output_video, plan_file, segments_dir, worker_id, num_workers, max_clips, workers, crf, game_gain, interp_mode):
    t0 = time.time()
    tfps = CONFIG["target_fps"]

    if stage == "plan":
        src = Path(input_video).resolve()
        aud = Path(input_audio).resolve()
        v_info = probe_media(src)
        a_info = probe_media(aud)
        a_beats = detect_music_beats(aud)
        v_anchors = detect_video_anchors(src, v_info, max_anchors=max_clips)
        segments, meta = build_continuous_segments(v_info["duration"], a_info["duration"], v_anchors, a_beats)
        Path(plan_file).write_text(json.dumps({
            "version": "2.0",
            "v_dur": v_info["duration"],
            "a_dur": a_info["duration"],
            "has_game_audio": v_info["has_audio"],
            "effective_a_dur": meta["effective_a_dur"],
            "beat_pool": len(a_beats),
            "anchors": len(v_anchors),
            "matched_hits": meta["matched_hits"],
            "tiers": meta["tiers"],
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
        tc = meta["tiers"]
        print(
            f"PLAN v2 READY: {len(segments)} segs | tiers(T3={tc[3]},T2={tc[2]},T1={tc[1]}) | "
            f"game_audio={v_info['has_audio']} | v={v_info['duration']:.1f}s a={a_info['duration']:.1f}s "
            f"out={meta['total_out_dur']:.1f}s | calm={meta['min_calm_ratio']:.2f}..{meta['max_calm_stretch']:.2f}x "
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
        has_audio = bool(plan.get("has_game_audio", False)) and probe_media(src)["has_audio"]
        buckets = assign_segments_lpt(segments, num_workers)
        assigned_ids = set(buckets.get(worker_id, []))
        my_tasks = [
            (i, len(segments), src, out_dir, seg, tfps, crf, has_audio, interp_mode)
            for i, seg in enumerate(segments, 1)
            if i in assigned_ids
        ]
        if not my_tasks:
            print(f"WORKER {worker_id+1}/{num_workers} | No segments assigned — exiting cleanly.", flush=True)
            return
        n_threads = workers if workers > 0 else max(1, min(4, os.cpu_count() or 2))
        print(
            f"WORKER {worker_id+1}/{num_workers} | Assigned {len(my_tasks)}/{len(segments)} segs | "
            f"game_audio={has_audio} | crf={crf} | interp={interp_mode} | Threads: {n_threads}",
            flush=True
        )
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
        game_wav = _concat_game_wavs(seg_dir, chunks) if game_gain > 0.0 else None
        merged_dur, info_tag = mux_final_audio(merged, aud, out, game_wav=game_wav, game_gain=game_gain)
        print(f"MERGE v2 DONE ({len(chunks)} chunks, {merged_dur:.2f}s, {info_tag}) in {time.time()-t0:.1f}s -> {out}", flush=True)
        return

    # Unified local mode (all)
    src = Path(input_video).resolve()
    aud = Path(input_audio).resolve()
    out = Path(output_video).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    v_info = probe_media(src)
    a_info = probe_media(aud)
    a_beats = detect_music_beats(aud)
    v_anchors = detect_video_anchors(src, v_info, max_anchors=max_clips)
    segments, meta = build_continuous_segments(v_info["duration"], a_info["duration"], v_anchors, a_beats)
    print(f"LOCAL v2 PLAN: {len(segments)} segs | tiers={meta['tiers']} | game_audio={v_info['has_audio']} | out={meta['total_out_dur']:.1f}s", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="cloud_director_"))
    try:
        n_threads = workers if workers > 0 else max(1, min(4, os.cpu_count() or 2))
        tasks = [(i, len(segments), src, tmp, seg, tfps, crf, v_info["has_audio"], interp_mode) for i, seg in enumerate(segments, 1)]
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            for fut in as_completed([pool.submit(render_segment, t) for t in tasks]):
                print(fut.result()[2], flush=True)
        chunks = sorted(tmp.glob("seg_*.mp4"))
        lst = tmp / "list.txt"
        lst.write_text("\n".join(f"file '{c}'" for c in chunks), encoding="utf-8")
        merged = tmp / "merged.mp4"
        run_checked(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
        game_wav = _concat_game_wavs(tmp, chunks) if (v_info["has_audio"] and game_gain > 0.0) else None
        merged_dur, info_tag = mux_final_audio(merged, aud, out, game_wav=game_wav, game_gain=game_gain)
        print(f"DIRECTOR'S CUT v2 DONE ({merged_dur:.2f}s, {info_tag}) in {time.time()-t0:.1f}s -> {out}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
