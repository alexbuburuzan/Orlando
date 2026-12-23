"""Span / mouthing overlays for clip videos: the progress bar under each frame and the timeline strip.

Shared by the dataset viewer, `eval.py` and `sequence_gen.py`; `overlay_progress` is the one preview style.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from PIL import Image, ImageDraw, ImageFont


def frames_to_pils(video: torch.Tensor) -> list[Image.Image]:
    """[T, C, H, W] in [0, 1] -> list of PIL RGB frames."""
    from PIL import Image  # noqa: PLC0415

    arr = video.clamp(0, 1).mul(255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(f) for f in arr]


# Active conditioning frame = red, the other conditioning candidates = cyan; spans and mouthings
# get their own hue each (`annotation_colours`).
COND_COL = (214, 39, 40)
CAND_COL = (60, 180, 255)


def hue_colour(i: int, sat: float = 0.75, val: float = 0.85) -> tuple[int, int, int]:
    """Distinct colour per annotation index: golden-ratio hue steps stay well separated for any count."""
    import colorsys  # noqa: PLC0415

    r, g, b = colorsys.hsv_to_rgb((0.08 + i * 0.618033988749895) % 1.0, sat, val)
    return round(r * 255), round(g * 255), round(b * 255)


def annotation_colours(n_spans: int, mouthings: Sequence[dict]) -> tuple[list, list]:
    """One colour per spot; a mouthing that names a spot shares its colour, any other gets its own."""
    span_cols = [hue_colour(i) for i in range(n_spans)]
    mouth_cols, k = [], n_spans
    for m in mouthings:
        spot = m.get("spot")
        if spot is not None and 0 <= spot < n_spans:
            mouth_cols.append(span_cols[spot])
        else:
            mouth_cols.append(hue_colour(k))
            k += 1
    return span_cols, mouth_cols


def tint(col: tuple[int, int, int], amount: float = 0.55) -> tuple[int, int, int]:
    return tuple(round(c + (255 - c) * amount) for c in col)


def pack_lanes(intervals: Sequence[tuple[int, int]]) -> list[int]:
    """First-fit lane per inclusive interval so overlapping ones do not overdraw each other."""
    ends: list[int] = []
    lanes = []
    for start, end in intervals:
        lane = next((i for i, e in enumerate(ends) if start > e), len(ends))
        if lane == len(ends):
            ends.append(end)
        else:
            ends[lane] = end
        lanes.append(lane)
    return lanes


def mouth_intervals(mouthings: Sequence[dict], mouth_span: int = 0) -> list[tuple[int, int]]:
    return [(m.get("start", m["frame"] - mouth_span), m.get("end", m["frame"])) for m in mouthings]


@functools.lru_cache(maxsize=None)
def font_path(bold: bool) -> str | None:
    """Libertinus Sans (``~/.fonts`` or fontconfig), else DejaVu Sans; None means PIL's bitmap default."""
    import subprocess  # noqa: PLC0415

    style = "Bold" if bold else "Regular"
    candidates = [Path("~/.fonts").expanduser() / f"LibertinusSans-{style}.otf"]
    try:
        hit = subprocess.run(
            ["fc-match", "-f", "%{file}", f"Libertinus Sans:{style.lower()}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        if "Libertinus" in hit:
            candidates.append(Path(hit))
    except (OSError, subprocess.SubprocessError):
        pass
    candidates.append(Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"))
    return next((str(c) for c in candidates if c.is_file()), None)


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from PIL import ImageFont  # noqa: PLC0415

    path = font_path(bold)
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()


def label_box(
    db: ImageDraw.ImageDraw,
    text: str,
    col: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    y: int,
    left: int | None = None,
    right: int | None = None,
) -> int:
    """A filled label anchored at ``left`` or ending at ``right``; returns the y for the next one."""
    x0_, y0_, x1_, y1_ = db.textbbox((0, 0), text, font=font)
    tw, th = x1_ - x0_, y1_ - y0_
    x = left if left is not None else right - tw - 8
    db.rectangle([x, y, x + tw + 8, y + th + 8], fill=col)
    db.text((x + 4 - x0_, y + 4 - y0_), text, fill=(255, 255, 255), font=font)
    return y + th + 12


def overlay_progress(  # noqa: PLR0915
    video: torch.Tensor,
    spans: Sequence[Sequence[int]],
    cond_idx: int = -1,
    cond_candidates: tuple[int, ...] = (),
    mouthings: Sequence[dict] = (),
    mouth_span: int = 0,
    span_labels: Sequence[str] = (),
    references: Sequence[Sequence[Image.Image] | None] = (),
) -> torch.Tensor:
    """Bake a per-frame progress bar under each frame and draw a coloured border when the
    frame is inside a gloss span (that span's colour), is the active conditioning frame (red), or is
    one of the other conditioning candidates (cyan). Every spot and mouthing has its own colour
    (``annotation_colours``); the gloss is written top-right and the mouthed word top-left on the
    frames of its interval (``start``..``end``, default ending at the peak ``frame``), and a row of mouthing
    intervals sits under the gloss row of the bar.
    ``references`` (per span, the in-context clip's frames or None) doubles the width: the right half
    plays each reference stretched onto its span, as the model saw it.
    ``video`` is ``[T, C, H, W]`` in ``[0, 1]`` -> ``[T, C, H+bar, W]`` (or ``2W``).
    """
    import numpy as np  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415

    pils = frames_to_pils(video)
    n = len(pils)
    w, h = pils[0].size
    border = max(4, w // 160)
    pad = 10
    span_lanes, lanes = pack_lanes(spans), pack_lanes(mouth_intervals(mouthings, mouth_span))
    n_span_lanes = max(span_lanes, default=0) + 1
    top, mid, pr_h = 6, 4, 8  # bar layout: margin, gloss row, gap, mouthing row, gap, progress row
    tl_h = max(10, 4 * n_span_lanes)  # gloss row: one lane per overlapping span
    lane_h = tl_h // n_span_lanes
    mo_h = 4 * (max(lanes) + 1) if mouthings else 0  # one 4 px lane per overlapping mouthing interval
    bar_h = top + tl_h + mid + mo_h + (mid if mouthings else 0) + pr_h + 6
    track, prog_bg, prog_fg, play = (225, 225, 225), (205, 205, 205), (90, 200, 255), (30, 30, 30)
    span_cols, mouth_cols = annotation_colours(len(spans), mouthings)
    cand = set(cond_candidates) - {cond_idx}  # other candidates (active drawn red on top)
    xf = lambda f: round(pad + (w - 2 * pad) * f / max(n - 1, 1))  # noqa: E731
    font = load_font(max(14, w // 28))
    refs = [r if r else None for r in references]
    panel = w if any(refs) else 0  # reference panel on the right, present only when any span has one
    out = []
    for f, im in enumerate(pils):
        in_spans = [i for i, (s, e) in enumerate(spans) if s <= f <= e]
        is_cond = f == cond_idx
        is_cand = f in cand
        db = ImageDraw.Draw(im)
        if is_cond or in_spans or is_cand:  # priority: active cond (red) > gloss (its colour) > candidate (cyan)
            col = COND_COL if is_cond else (span_cols[in_spans[0]] if in_spans else CAND_COL)
            for k in range(border):
                db.rectangle([k, k, w - 1 - k, h - 1 - k], outline=col)
        y = border + 4
        for i in in_spans:  # gloss top-right
            label = span_labels[i] if i < len(span_labels) else f"span {i}"
            y = label_box(db, label, span_cols[i], font, y, right=w - border - 4)
        y = border + 4
        for m, col in zip(mouthings, mouth_cols, strict=True):  # mouthed word top-left, over its interval
            if m.get("start", m["frame"] - mouth_span) <= f <= m.get("end", m["frame"]):
                y = label_box(db, f"“{m['word']}”", col, font, y, left=border + 4)
        canvas = Image.new("RGB", (w + panel, h + bar_h), (255, 255, 255))
        canvas.paste(im, (0, 0))
        if panel:
            _paste_reference(canvas, refs, spans, in_spans, span_cols, span_labels, f, w, h, border, font)
        d = ImageDraw.Draw(canvas)
        ty0, ty1 = h + top, h + top + tl_h
        d.rectangle([pad, ty0, w - pad, ty1], fill=track)  # window track
        for (s, e), col, lane in zip(spans, span_cols, span_lanes, strict=True):  # full colour while inside
            ly = ty0 + lane * lane_h
            d.rectangle([xf(s), ly, xf(e), ly + lane_h - 1], fill=col if s <= f <= e else tint(col))
        for c in cand:  # candidate cond ticks (thin cyan)
            cx = xf(c)
            d.rectangle([cx, ty0 - 2, cx, ty1 + 2], fill=CAND_COL)
        if cond_idx >= 0:
            cx = xf(cond_idx)
            d.rectangle([cx - 1, ty0 - 3, cx + 1, ty1 + 3], fill=COND_COL)  # active cond tick
        if mouthings:  # interval bands + peak ticks, one lane per overlapping interval
            my0, my1 = ty1 + mid, ty1 + mid + mo_h
            d.rectangle([pad, my0, w - pad, my1], fill=track)
            for m, lane, col in zip(mouthings, lanes, mouth_cols, strict=True):
                s0, s1 = m.get("start", m["frame"] - mouth_span), m.get("end", m["frame"])
                ms, me, mx, ly = xf(s0), xf(s1), xf(m["frame"]), my0 + 4 * lane
                shade = col if s0 <= f <= s1 else tint(col)
                d.rectangle([ms, ly, me, ly + 3], fill=shade)
                d.rectangle([mx - 1, ly - 1, mx + 1, ly + 4], fill=shade)
            ty1 = my1
        py0, py1 = ty1 + mid, ty1 + mid + pr_h
        d.rectangle([pad, py0, w - pad, py1], fill=prog_bg)  # progress track
        d.rectangle([pad, py0, xf(f), py1], fill=prog_fg)  # progress fill
        d.line([xf(f), ty0 - 3, xf(f), py1 + 1], fill=play, width=2)  # playhead
        out.append(np.asarray(canvas))
    arr = np.stack(out)  # [T, H+bar, W, 3] uint8
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255.0)


def _paste_reference(  # noqa: PLR0913, PLR0917
    canvas: Image.Image,
    refs: Sequence[Sequence[Image.Image] | None],
    spans: Sequence[Sequence[int]],
    in_spans: Sequence[int],
    span_cols: Sequence[tuple[int, int, int]],
    span_labels: Sequence[str],
    f: int,
    w: int,
    h: int,
    border: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Right panel: the active span's reference at the frame RoPE maps to ``f``, else a blank panel."""
    from PIL import ImageDraw  # noqa: PLC0415

    d = ImageDraw.Draw(canvas)
    active = next((i for i in in_spans if i < len(refs) and refs[i]), None)
    if active is None:
        d.rectangle([w, 0, 2 * w - 1, h - 1], fill=(235, 235, 235))
        return
    s, e = spans[active][0], spans[active][1]
    frames = refs[active]
    k = round((f - s) / max(e - s, 1) * (len(frames) - 1))
    canvas.paste(frames[k].resize((w, h)), (w, 0))
    for j in range(border):
        d.rectangle([w + j, j, 2 * w - 1 - j, h - 1 - j], outline=span_cols[active])
    label = span_labels[active] if active < len(span_labels) else f"span {active}"
    label_box(d, f"ref: {label}", span_cols[active], font, border + 4, left=w + border + 4)


def timeline_image(
    num_frames: int,
    spans: list[tuple[int, int]],
    cond_idx: int,
    cond_candidates: tuple[int, ...] = (),
    mouthings: Sequence[dict] = (),
    span_labels: Sequence[str] = (),
) -> Image.Image:
    """A horizontal bar over the window: every gloss span shaded in its own colour, candidate cond frames
    marked cyan, the active cond frame red, mouthing intervals below with the peak ticked (a mouthing that
    names a spot shares its colour)."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    span_lanes, lanes = pack_lanes(spans), pack_lanes(mouth_intervals(mouthings))
    n_span_lanes, n_lanes = max(span_lanes, default=0) + 1, (max(lanes) + 1 if mouthings else 0)
    span_cols, mouth_cols = annotation_colours(len(spans), mouthings)
    w, h, pad = 900, 90 + (50 + 10 * n_lanes if mouthings else 0), 30
    cell = (w - 2 * pad) / max(num_frames - 1, 1)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    tfont = load_font(13, bold=False)
    x0 = lambda f: int(pad + f * cell)  # noqa: E731
    y_top, y_bot = 34, 62
    lane_h = (y_bot - y_top) / n_span_lanes
    for (s, e), col, lane in zip(spans, span_cols, span_lanes, strict=True):  # gloss spans, a lane per overlap
        ly = y_top + lane * lane_h
        d.rectangle([x0(s), round(ly), x0(e), round(ly + lane_h)], fill=tint(col))
    d.rectangle([x0(0), y_top, x0(num_frames - 1), y_bot], outline=(120, 120, 120))  # window track
    for f in range(0, num_frames, max(1, num_frames // 20)):
        d.line([x0(f), y_bot, x0(f), y_bot + 5], fill=(150, 150, 150))
        d.text((x0(f) - 5, y_bot + 7), str(f), fill=(90, 90, 90), font=tfont)
    for c in cond_candidates:  # candidate cond markers (cyan, thin)
        if c == cond_idx:
            continue
        d.line([x0(c), y_top - 5, x0(c), y_bot + 5], fill=CAND_COL, width=2)
    cx = x0(cond_idx)
    d.line([cx, y_top - 8, cx, y_bot + 8], fill=(214, 39, 40), width=3)  # active cond marker
    d.text((cx - 12, 8), f"cond {cond_idx}", fill=(214, 39, 40), font=tfont)
    for i, ((s, e), col) in enumerate(zip(spans, span_cols, strict=True)):
        label = span_labels[i] if i < len(span_labels) else ""
        d.text((x0(s), 8 + 12 * (i % 2)), f"{label} [{s}-{e}]", fill=col, font=tfont)
    if mouthings:  # interval bands under the frame axis (a lane per overlap), peak ticked through both rows
        my0, my1 = y_bot + 22, y_bot + 22 + 10 * n_lanes
        d.rectangle([x0(0), my0, x0(num_frames - 1), my1], outline=(120, 120, 120))
        for i, (m, lane, col) in enumerate(zip(mouthings, lanes, mouth_cols, strict=True)):
            mx, ly = x0(m["frame"]), my0 + 10 * lane
            d.rectangle([x0(m.get("start", m["frame"])), ly, mx, ly + 9], fill=col)
            d.line([mx, y_top - 4, mx, my1 + 4], fill=col, width=3)
            d.text((mx - 3 * len(m["word"]), my1 + 6 + 12 * (i % 2)), m["word"], fill=col, font=tfont)
        d.text(
            (w - 330, h - 16),
            "mouthing interval + peak; naming a spot shares its colour",
            fill=(90, 90, 90),
            font=tfont,
        )
    if cond_candidates:
        d.text((pad, h - 16), f"{len(cond_candidates)} cond candidates (cyan) · active red", fill=CAND_COL, font=tfont)
    return img
