#!/usr/bin/env python3
import os
import json
import shutil
import subprocess
import click

BASE_DIR = os.path.expanduser("~/VideoStudio")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DOWNLOADS_DIR = os.path.expanduser("~/storage/downloads")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DOWNLOADS_DIR, exist_ok=True)


def _probe_audio_and_dur(path: str) -> tuple[bool, float]:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    if res.returncode != 0:
        return False, 0.0
    data = json.loads(res.stdout)
    has_a = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    dur = float(data.get("format", {}).get("duration") or 0.0)
    return has_a, dur


def mix_ducked_bg_music(in_video: str, out_video: str) -> str:
    """Mix background music with sidechain ducking ONLY AFTER ASR & retake surgery."""
    from smart_pacing_audio import find_bg_music, load_audio_config

    music_path = find_bg_music()
    if not music_path:
        return in_video
    has_a, dur = _probe_audio_and_dur(in_video)
    if not has_a or dur <= 0.1:
        return in_video

    cfg = load_audio_config()
    bg_vol = float(cfg.get("audio", {}).get("bg_music_volume", 0.08))
    duck_ratio = float(cfg.get("audio", {}).get("ducking_ratio", 6.0))
    fade_out_st = max(0.0, dur - 1.8)

    fc = (
        f"[0:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[voice_main][voice_sc];"
        f"[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{dur:.4f},asetpts=PTS-STARTPTS,"
        f"highpass=f=60,lowpass=f=12000,volume={bg_vol:.3f},"
        f"afade=t=in:st=0:d=0.8,afade=t=out:st={fade_out_st:.4f}:d=1.8[bg_pre];"
        f"[bg_pre][voice_sc]sidechaincompress=threshold=0.025:ratio={duck_ratio}:attack=25:release=380:makeup=1[bg_ducked];"
        f"[voice_main][bg_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        f"aresample=48000[a_out]"
    )
    click.secho(f"[Post-Surgery Mix] Ducking music bed: {os.path.basename(music_path)} (48kHz)", fg="magenta", bold=True)
    res = subprocess.run([
        "ffmpeg", "-hide_banner", "-y",
        "-i", in_video,
        "-stream_loop", "-1", "-i", music_path,
        "-filter_complex", fc,
        "-map", "0:v", "-map", "[a_out]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", out_video
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if res.returncode != 0:
        click.secho(f"[Post-Surgery Mix] Skipped due to FFmpeg error: {res.stderr[-300:]}", fg="yellow")
        return in_video
    return out_video


@click.command()
@click.option("--input", "-i", "input_video", required=True)
@click.option("--preset", default="viral_reels", show_default=True)
@click.option("--skip-jumpcut", is_flag=True, default=False)
@click.option("--no-music", is_flag=True, default=False, help="Skip post-surgery background music mix")
@click.option("--skip-broll", is_flag=True, default=False, help="Skip fetching B-Roll clips from broll_cues")
@click.option("--reframe", type=click.Choice(["off", "auto", "face", "motion", "center", "blur-pad"]), default="off", show_default=True, help="Smart 9:16 reframe before pacing")
@click.option("--ab-hooks", type=click.Choice(["off", "preview", "full"]), default="off", show_default=True, help="Generate 3 A/B Hook variants + cover thumbnails")
@click.option("--transcript", "-t", "transcript_path", default=None)
@click.option("--output", "-o", "final_output", default=None)
def main(input_video, preset, skip_jumpcut, no_music, skip_broll, reframe, ab_hooks, transcript_path, final_output):
    input_video = os.path.expanduser(input_video)
    base_name = os.path.splitext(os.path.basename(input_video))[0]

    # Guard: external transcripts (e.g., cloud-whisper) match the uncut input timeline
    if transcript_path and not skip_jumpcut:
        click.secho("[Sync Guard] External transcript provided — auto-skipping jumpcut to preserve timestamps.", fg="yellow", bold=True)
        skip_jumpcut = True

    # 0. Optional Smart 9:16 Reframe (auto-skips already-9:16 unless blur-pad is requested)
    if reframe != "off":
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json", input_video],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        need_reframe = True
        if pr.returncode == 0 and reframe != "blur-pad":
            vs = (json.loads(pr.stdout).get("streams") or [{}])[0]
            vw, vh = float(vs.get("width") or 0), float(vs.get("height") or 0)
            if vw > 0 and vh > 0 and abs((vw / vh) - (9.0 / 16.0)) < 0.08:
                click.secho("[Smart Reframe] Input is already ~9:16 — skipping re-encode.", fg="yellow")
                need_reframe = False
        if need_reframe:
            reframed_video = os.path.join(OUTPUT_DIR, f"{base_name}_reframed_{reframe}.mp4")
            subprocess.run([
                "python3", os.path.join(BASE_DIR, "smart_reframe.py"),
                "-i", input_video, "-o", reframed_video, "--mode", reframe
            ], check=True)
            input_video = reframed_video

    # 1. Pure-voice pacing & broadcast vocal chain (NO music yet so ASR & retake cuts stay clean!)
    if skip_jumpcut:
        paced_video = input_video
    else:
        paced_video = os.path.join(OUTPUT_DIR, f"{base_name}_paced.mp4")
        subprocess.run([
            "python3", os.path.join(BASE_DIR, "smart_pacing_audio.py"),
            "-i", input_video, "-o", paced_video, "--no-music"
        ], check=True)

    # 2. Transcription OR canonical normalization of external cloud-whisper JSON / SRT
    if not transcript_path:
        tmp_vid = os.path.join(OUTPUT_DIR, f"{base_name}_asr_tmp.mp4")
        subprocess.run([
            "python3", os.path.join(BASE_DIR, "auto_captions_pro.py"),
            "-i", paced_video, "-o", tmp_vid, "--model", "medium", "--lang", "ar", "--transcribe-only"
        ], check=True)
        transcript_path = os.path.join(OUTPUT_DIR, f"{base_name}_asr_tmp_transcript.json")
    else:
        canon_in = os.path.join(OUTPUT_DIR, f"{base_name}_canon_transcript.json")
        subprocess.run([
            "python3", os.path.join(BASE_DIR, "transcript_adapter.py"),
            "-i", os.path.expanduser(transcript_path), "-o", canon_in
        ], check=True)
        transcript_path = canon_in

    # 3. Semantic Director (Gemini + retake surgery preserving remapped words[] + Viral Kit)
    clean_video = os.path.join(OUTPUT_DIR, f"{base_name}_clean_surgical.mp4")
    clean_json = os.path.join(OUTPUT_DIR, f"{base_name}_clean_transcript.json")
    plan_json = os.path.join(OUTPUT_DIR, "ai_director_plan.json")
    subprocess.run([
        "python3", os.path.join(BASE_DIR, "gemini_director.py"),
        "-v", paced_video,
        "-t", transcript_path,
        "-ov", clean_video,
        "-ot", clean_json,
        "-op", plan_json
    ], check=True)

    # 3.2 Per-video AI B-Roll fetch driven by post-cut broll_cues (offline-safe)
    broll_manifest = os.path.join(OUTPUT_DIR, f"{base_name}_broll_manifest.json")
    if not skip_broll:
        r_br = subprocess.run([
            "python3", os.path.join(BASE_DIR, "auto_broll_fetcher.py"),
            "-t", clean_json,
            "-p", plan_json,
            "-m", broll_manifest,
            "--max-clips", "3"
        ], check=False)
        if r_br.returncode != 0:
            click.secho("[B-Roll] Fetch step skipped gracefully (network/source unavailable).", fg="yellow")

    # 3.5 Post-surgery ducked background music bed (only after cuts are finalized!)
    if no_music:
        vfx_input = clean_video
    else:
        mixed_video = os.path.join(OUTPUT_DIR, f"{base_name}_clean_mixed.mp4")
        vfx_input = mix_ducked_bg_music(clean_video, mixed_video)

    # 4. Cinematic Render V20 PRO (AI Hook + Glass HUD + B-Roll + BiDi-Native RTL Sweep / Word-Pop)
    if not final_output:
        final_output = os.path.join(OUTPUT_DIR, f"{base_name}_FINAL_V20_PRO.mp4")
    else:
        final_output = os.path.expanduser(final_output)
    vfx_cmd = [
        "python3", os.path.join(BASE_DIR, "studio_vfx_v14.py"),
        "-i", vfx_input,
        "-t", clean_json,
        "-p", plan_json,
        "-o", final_output,
    ]
    if os.path.exists(broll_manifest):
        vfx_cmd.extend(["-m", broll_manifest])
    subprocess.run(vfx_cmd, check=True)

    # 4.5 Optional A/B Hook Variants + Cover Thumbnails (clean vfx_input -> no double-banner!)
    if ab_hooks != "off":
        ab_dir = os.path.join(OUTPUT_DIR, f"{base_name}_ab_hooks")
        ass_guess = os.path.splitext(final_output)[0] + "_rtl_sweep.ass"
        ab_cmd = [
            "python3", os.path.join(BASE_DIR, "ab_hooks.py"),
            "-i", vfx_input, "-o", ab_dir,
            "-p", plan_json, "-t", clean_json, "--mode", ab_hooks,
        ]
        if os.path.exists(ass_guess):
            ab_cmd.extend(["-a", ass_guess])
        if ab_hooks == "full":
            ab_cmd.extend(["--tail-video", final_output])
        subprocess.run(ab_cmd, check=True)
        dl_ab = os.path.join(DOWNLOADS_DIR, f"{base_name}_ab_hooks")
        shutil.copytree(ab_dir, dl_ab, dirs_exist_ok=True)
        click.secho(f"[Delivered A/B Hooks] {dl_ab}", fg="green", bold=True)

    # 5. Deliver Final Video + Viral Kit to Downloads
    dl_target = os.path.join(DOWNLOADS_DIR, os.path.basename(final_output))
    shutil.copy2(final_output, dl_target)
    click.secho(f"[Delivered Video] {dl_target}", fg="cyan", bold=True)

    kit_file = os.path.splitext(clean_video)[0] + "_Viral_Kit.md"
    if os.path.exists(kit_file):
        dl_kit = os.path.join(DOWNLOADS_DIR, f"{base_name}_Viral_Kit.md")
        shutil.copy2(kit_file, dl_kit)
        click.secho(f"[Delivered Viral Kit] {dl_kit}", fg="green", bold=True)


if __name__ == "__main__":
    main()
