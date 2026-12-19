#!/usr/bin/env python3
"""Canonical transcript adapter bridging cloud-whisper, local chunks, and SRT."""
from __future__ import annotations
import argparse
import difflib
import json
import re
from pathlib import Path

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_PUNCT_STRIP = re.compile(r"[^\w\u0600-\u06FF]+")


def _norm_tok(token: str) -> str:
    t = _AR_DIACRITICS.sub("", (token or "").lower())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return _PUNCT_STRIP.sub("", t)


def _char_weighted_words(tokens: list[str], start: float, end: float) -> list[dict]:
    if not tokens:
        return []
    start = float(start)
    end = max(start + 0.08 * len(tokens), float(end))
    weights = [max(2, len(t)) for t in tokens]
    total_w = float(sum(weights))
    span = end - start
    cur = start
    out = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        dur = span * (w / total_w)
        nxt = end if idx == len(tokens) - 1 else cur + dur
        out.append({"word": tok, "start": round(cur, 3), "end": round(nxt, 3), "prob": 1.0})
        cur = nxt
    return out


def align_text_to_words(text: str, words: list[dict] | None, ch_start: float, ch_end: float) -> list[dict]:
    """Align (possibly Gemini-edited) text back to Whisper word-level timestamps."""
    tokens = [t for t in (text or "").split() if t.strip()]
    if not tokens:
        return []
    ch_start = float(ch_start)
    ch_end = max(ch_start + 0.15, float(ch_end))
    if not words:
        return _char_weighted_words(tokens, ch_start, ch_end)

    raw = []
    for w in words:
        wt = str(w.get("word", w.get("text", ""))).strip()
        if not wt:
            continue
        ws = float(w.get("start", ch_start))
        we = float(w.get("end", ws + 0.04))
        raw.append({
            "word": wt,
            "start": round(ws, 3),
            "end": round(max(ws + 0.02, we), 3),
            "prob": round(float(w.get("probability", w.get("prob", 1.0))), 3),
        })
    if not raw:
        return _char_weighted_words(tokens, ch_start, ch_end)
    if len(tokens) == len(raw):
        return [
            {"word": tokens[i], "start": raw[i]["start"], "end": raw[i]["end"], "prob": raw[i]["prob"]}
            for i in range(len(tokens))
        ]

    sm = difflib.SequenceMatcher(None, [_norm_tok(r["word"]) for r in raw], [_norm_tok(t) for t in tokens], autojunk=False)
    out: list[dict | None] = [None] * len(tokens)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                r = raw[i1 + k]
                out[j1 + k] = {"word": tokens[j1 + k], "start": r["start"], "end": r["end"], "prob": r["prob"]}
        elif tag == "replace":
            span_s = raw[i1]["start"]
            span_e = max(span_s + 0.05, raw[i2 - 1]["end"])
            for k, item in enumerate(_char_weighted_words(tokens[j1:j2], span_s, span_e)):
                out[j1 + k] = item

    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        prev_end = out[i - 1]["end"] if i > 0 and out[i - 1] else ch_start
        next_start = out[j]["start"] if j < len(out) and out[j] else ch_end
        if next_start <= prev_end:
            next_start = prev_end + 0.06 * (j - i)
        for k, item in enumerate(_char_weighted_words(tokens[i:j], prev_end, next_start)):
            out[i + k] = item
        i = j

    # Ensure strictly monotonic timestamps
    cur = ch_start
    final = []
    for item in out:
        if item is None:
            continue
        st = max(cur, float(item["start"]))
        en = max(st + 0.03, float(item["end"]))
        final.append({"word": item["word"], "start": round(st, 3), "end": round(en, 3), "prob": item["prob"]})
        cur = en
    return final


def _parse_srt_time(ts: str) -> float:
    hh, mm, rest = ts.strip().replace(",", ".").split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(rest)


def parse_srt(content: str) -> list[dict]:
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    chunks = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        t_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if t_idx is None:
            continue
        a, b = lines[t_idx].split("-->", 1)
        st, en = _parse_srt_time(a), _parse_srt_time(b)
        txt = " ".join(lines[t_idx + 1:]).strip()
        if txt:
            chunks.append({"start": round(st, 3), "end": round(max(st + 0.1, en), 3), "text": txt, "words": []})
    return chunks


def normalize_transcript(data: dict) -> dict:
    raw_items = None
    src_fmt = "unknown"
    if isinstance(data.get("chunks"), list):
        raw_items = data["chunks"]
        src_fmt = "chunks"
    elif isinstance(data.get("segments"), list):
        raw_items = data["segments"]
        src_fmt = "cloud_whisper_segments"
    else:
        raise ValueError("Unsupported transcript JSON: expected 'chunks' or 'segments' list.")

    chunks = []
    for idx, item in enumerate(raw_items):
        if "start" in item and "end" in item:
            st, en = float(item["start"]), float(item["end"])
        elif isinstance(item.get("timestamp"), (list, tuple)) and len(item["timestamp"]) == 2:
            st = float(item["timestamp"][0] or 0.0)
            en = float(item["timestamp"][1] if item["timestamp"][1] is not None else st + 0.5)
        else:
            continue
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        words = align_text_to_words(txt, item.get("words") or [], st, en) if item.get("words") else []
        chunks.append({
            "id": int(item.get("id", idx)) if "chunks" == src_fmt else idx,
            "start": round(st, 3),
            "end": round(max(st + 0.1, en), 3),
            "text": txt,
            "words": words,
        })

    # Attach inter-segment pause metadata for dramatic-pause protection
    for i, ch in enumerate(chunks):
        ch["gap_before"] = round(max(0.0, ch["start"] - chunks[i - 1]["end"]), 3) if i > 0 else 0.0
        ch["gap_after"] = round(max(0.0, chunks[i + 1]["start"] - ch["end"]), 3) if i + 1 < len(chunks) else 0.0

    out = {
        "source_format": src_fmt,
        "language": data.get("language", "ar"),
        "chunks": chunks,
    }
    if "forced_drop_ids" in data:
        out["forced_drop_ids"] = data["forced_drop_ids"]
    return out


def load_canonical_transcript(path: str | Path) -> dict:
    p = Path(path).expanduser()
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".srt":
        return normalize_transcript({"chunks": parse_srt(text), "language": "ar"})
    return normalize_transcript(json.loads(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    pack = load_canonical_transcript(args.input)
    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    n_words = sum(len(c.get("words", [])) for c in pack["chunks"])
    print(f"ADAPTER OK: {pack['source_format']} -> {len(pack['chunks'])} chunks, {n_words} timed words -> {out}")


if __name__ == "__main__":
    main()
