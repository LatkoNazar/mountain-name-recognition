"""Render the Ettin prediction replay with Pillow and FFmpeg."""

import subprocess
from functools import lru_cache
from math import cos, exp, sin

import torch
from PIL import Image, ImageDraw, ImageFont

from inference import MountainNER
from src.bio import ROOT, TOKEN
from src.encoder import encode, predict


def main():
    torch.set_num_threads(4)
    ner = MountainNER()

    lines = [
        "In the Alps, we climbed Mont Blanc.",
        "Our next expedition took us to the",
        "Himalayas, where we saw Mount Everest",
        "from a distance.",
    ]
    sentence = " ".join(lines)
    entities = ner(sentence)
    tokens = list(TOKEN.finditer(sentence))
    rows = [([m.group() for m in tokens], ["O"] * len(tokens))]
    labels = predict(ner.model, ner.tokenizer, encode(ner.tokenizer, rows), 1)[0]
    if len(entities) > 4:
        raise ValueError("This four-row demo needs a shorter example")

    W, H = 1920, 1080
    bg = "#0d1117"
    ink = "#f3f0e9"
    gold = "#ffbb50"
    dim = "#a0afbf"
    rule = "#35404b"
    mint = "#65dbc9"

    @lru_cache(None)
    def font(t, size):
        path = {
            "sans": "NimbusSans-Regular",
            "bold": "NimbusSans-Bold",
            "roman": "NimbusRoman-Regular",
            "italic": "NimbusRoman-Italic",
            "cond": "NimbusSansNarrow-Bold",
        }
        return ImageFont.truetype(
            "/usr/share/fonts/opentype/urw-base35/" + path[t] + ".otf"
            if t in path
            else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            size,
        )

    def txt(x, y, s, size=24, f="mono", c=ink):
        d.text((x, y), s, font=font(f, size), fill=c, anchor="ls")

    def line(x, y, u, v, c=rule, w=2):
        d.line((x, y, u, v), fill=c, width=w)

    def ramp(x):
        return min(1, max(0, x))

    def smooth(x):
        x = ramp(x)
        return x * x * (3 - 2 * x)

    def pos(i):
        for j, s in enumerate(lines):
            if i <= len(s):
                return 90 + font("roman", 64).getlength(s[:i]), 476 + j * 100
            i -= len(s) + 1
        return 90, 476

    print(entities, flush=True)
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(ROOT / "assets/ettin-68m.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    base = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(base)
    txt(86, 81, "NAZAR LATKO    /    LANGUAGE MODELS", 25)
    txt(1566, 81, "FIELD NOTES    01", 25, "mono", gold)
    line(86, 110, 1834, 110, rule, 2)
    txt(84, 255, "Mountain name", 102, "roman")
    txt(
        84 + font("roman", 102).getlength("Mountain name "),
        255,
        "recognition",
        102,
        "italic",
    )
    txt(
        90,
        321,
        "English   /   Named entity recognition   /   Ettin 68M    /    BIO",
        25,
        "mono",
        dim,
    )
    line(86, 358, 1834, 358, rule)
    line(1260, 358, 1260, 900, rule)
    line(86, 900, 1834, 900, rule)
    txt(1312, 416, "ENTITY", 24, "mono", dim)
    txt(1642, 416, "SPAN [a, b)", 24, "mono", dim)
    for j in range(4):
        line(1312, 447 + 93 * j, 1834, 447 + 93 * j)
    txt(1312, 870, "Offsets in Unicode characters", 24, "mono", dim)
    # A contour trace in the margin, generated from smooth elevation profiles.
    for j in range(11):
        pts = []
        for x in range(1340, 1835, 2):
            h = (
                78 * exp(-(((x - 1610) / 60) ** 2))
                + 36 * exp(-(((x - 1480) / 44) ** 2))
                + 42 * exp(-(((x - 1720) / 49) ** 2))
            ) * (1 - j / 14)
            pts.append(
                (
                    x,
                    250
                    + 6 * j
                    - h * (1 + 0.07 * sin(x * 0.15) + 0.032 * cos(x * 0.39)),
                )
            )
        d.line(pts, fill=gold if j == 0 else "#65798b", width=3 if j == 0 else 2)
    for frame in range(540):
        t = frame / 30
        im = base.copy()
        d = ImageDraw.Draw(im)
        frac = ramp((t - 1) / 13)
        i = frac * len(sentence)
        count = 0
        for j, e in enumerate(entities):
            x, y = pos(e["start"])
            r, _ = pos(e["end"])
            h = smooth((i - e["start"]) / (e["end"] - e["start"]))
            if h:
                d.rectangle((x - 2, y - 56, x + (r - x) * h, y + 12), fill="#392b19")
                line(x - 2, y + 12, x + (r - x) * h, y + 12, gold, 3)
            show = smooth((i - e["end"]) / 4)
            if i >= e["end"]:
                count += 1
            if show:
                yy = 508 + 93 * j + round(14 * (1 - show))
                txt(1312, yy, e["text"], 39, "roman", gold)
                txt(1660, yy, f"[{e['start']:>3}, {e['end']:>3})", 28, "mono", mint)
        for j, s in enumerate(lines):
            txt(90, 476 + j * 100, s, 64, "roman")
        if t >= 1 and frac < 1:
            k = int(i)
            x, y = pos(k)
            u, v = pos(k + 1)
            if v == y:
                x += (u - x) * (i - k)
            line(x, y - 61, x, y + 15, gold, 4)
        active = next((j for j, m in enumerate(tokens) if m.end() > i), len(tokens) - 1)
        for j, m in enumerate(tokens):
            x = 90 + int(1108 * j / len(tokens))
            shade = (
                rule
                if j > active
                else gold
                if labels[j].startswith("B")
                else mint
                if labels[j].startswith("I")
                else "#7992aa"
            )
            d.rectangle(
                (
                    x,
                    865 - (25 if j == active else 12),
                    x + int(1108 / len(tokens)) - 6,
                    871,
                ),
                fill=shade,
            )
        if frac == 1:
            txt(90, 961, "B   BEGIN", 26, "mono", gold)
            txt(405, 961, "I   INSIDE", 26, "mono", mint)
            txt(760, 961, "O   OUTSIDE", 26, "mono", dim)
        else:
            txt(90, 961, f"TOKEN   {active + 1:02d} / {len(tokens)}", 26, "mono", dim)
            txt(438, 961, tokens[active].group(), 38, "roman", ink)
            tag = labels[active]
            txt(
                871,
                961,
                tag,
                28,
                "mono",
                gold if tag.startswith("B") else mint if tag.startswith("I") else dim,
            )
        txt(
            1312,
            961,
            ("COMPLETE" if frac == 1 else "SCANNING" if t >= 1 else "READY")
            + f"     {count:02d} FOUND",
            31,
            "mono",
            mint if frac == 1 else gold,
        )
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    main()
