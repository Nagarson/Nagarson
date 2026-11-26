"""Draw the profile banner: the gap between neighbouring representable values in fp16 and bf16.

The plotted data is exact, not illustrative. For a normal float with exponent e and
m explicit mantissa bits, the gap to the next value (one ulp) is 2**(e - m):
fp16 has m = 10 and its largest finite value is 65504; bf16 has m = 7 and the
exponent range of fp32. Both axes are log2.

The fp16 gaps are cross-checked against struct's IEEE 754 binary16 encoding.
Standard library only. Run: python3 make_hero.py  (writes hero-dark.svg and hero-light.svg here)
"""

import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent

W, H = 1200, 320
X0, X1 = 540, 1150  # plot area, px
YB, YT = 262, 70  # baseline and top, px
LX0, LX1 = -14, 20  # log2 magnitude range
LY0, LY1 = -25, 13  # log2 gap range

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

THEMES = {
    "dark": dict(fg="#F0F6FC", muted="#8B949E", line="#30363D", accent="#66E3B4", bf16="#8B949E"),
    "light": dict(fg="#1F2328", muted="#59636E", line="#D1D9E0", accent="#1A7F5A", bf16="#818B98"),
}


def fp16_gap(e):
    """Gap above 2**e in fp16, read from the actual binary16 encoding."""
    x = struct.unpack("<H", struct.pack("<e", 2.0**e))[0]
    return struct.unpack("<e", struct.pack("<H", x + 1))[0] - 2.0**e


def px(lx):
    return X0 + (lx - LX0) / (LX1 - LX0) * (X1 - X0)


def py(ly):
    return YB - (ly - LY0) / (LY1 - LY0) * (YB - YT)


def steps(exponents, mant_bits, x_end):
    pts = []
    for e in exponents:
        y = py(e - mant_bits)
        pts.append((px(e), y))
        pts.append((px(min(e + 1, x_end)), y))
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for x, y in pts[1:]:
        d += f" L{x:.1f},{y:.1f}"
    return d


def check():
    for e in range(-14, 16):
        assert fp16_gap(e) == 2.0 ** (e - 10), e
    assert struct.unpack("<e", struct.pack("<H", 0x7BFF))[0] == 65504.0
    assert struct.unpack("<e", struct.pack("<H", 0x7C00))[0] == math.inf


def svg(t):
    c = THEMES[t]
    fp16_end = math.log2(65504)
    fp16 = steps(range(-14, 16), 10, fp16_end)
    bf16 = steps(range(-14, LX1), 7, LX1)
    wall = px(fp16_end)
    last16 = py(15 - 10)
    tick = lambda lx, label, sup=None: (
        f'<line x1="{px(lx):.1f}" y1="{YB}" x2="{px(lx):.1f}" y2="{YB + 6}" stroke="{c["line"]}" stroke-width="1.5"/>'
        f'<text x="{px(lx):.1f}" y="{YB + 26}" text-anchor="middle" font-family="{MONO}" font-size="15" fill="{c["muted"]}">{label}'
        + (f'<tspan dy="-7" font-size="11">{sup}</tspan>' if sup else "")
        + "</text>"
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">
<title id="t">Netanel Nagar: numerical correctness in ML and GPU software</title>
<desc id="d">A plot of the gap between neighbouring representable values against magnitude, both on log2 scales. The fp16 line is finer but ends at its largest finite value, 65504; past it, fp16 gives inf. The bf16 line is three bits coarser and keeps going. Exact values, computed by assets/make_hero.py.</desc>
<rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="10" fill="none" stroke="{c["line"]}" stroke-width="1.5"/>
<text x="54" y="132" font-family="{SANS}" font-size="62" font-weight="600" letter-spacing="-1.2" fill="{c["fg"]}">Netanel Nagar</text>
<text x="58" y="180" font-family="{SANS}" font-size="26" fill="{c["muted"]}">Numerical correctness</text>
<text x="58" y="213" font-family="{SANS}" font-size="26" fill="{c["muted"]}">in ML and GPU software</text>
<text x="58" y="258" font-family="{MONO}" font-size="18" fill="{c["muted"]}">fp16 · bf16 · int8 · fp8</text>
<text x="{X0}" y="44" font-family="{MONO}" font-size="14" fill="{c["muted"]}">gap to the next representable value (log₂), by magnitude</text>
<line x1="{X0}" y1="{YB}" x2="{X1}" y2="{YB}" stroke="{c["line"]}" stroke-width="1.5"/>
{tick(-14, "2", "-14")}{tick(0, "1")}
<path d="{bf16}" fill="none" stroke="{c["bf16"]}" stroke-width="1.6" stroke-linejoin="miter"/>
<path d="{fp16}" fill="none" stroke="{c["accent"]}" stroke-width="2.6" stroke-linejoin="miter"/>
<line x1="{wall:.1f}" y1="{YT - 8}" x2="{wall:.1f}" y2="{YB}" stroke="{c["accent"]}" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="{wall:.1f}" y="{YB + 26}" text-anchor="middle" font-family="{MONO}" font-size="15" fill="{c["accent"]}">65504</text>
<text x="{wall + 10:.1f}" y="{last16 + 5:.1f}" font-family="{MONO}" font-size="16" font-weight="600" fill="{c["accent"]}">inf</text>
<text x="{px(-5.5):.1f}" y="{py(-6 - 10) + 26:.1f}" font-family="{MONO}" font-size="15" font-weight="600" fill="{c["accent"]}">fp16</text>
<text x="{px(-8.5):.1f}" y="{py(-9 - 7) - 14:.1f}" font-family="{MONO}" font-size="15" fill="{c["muted"]}">bf16</text>
</svg>
"""


if __name__ == "__main__":
    check()
    for t in THEMES:
        (HERE / f"hero-{t}.svg").write_text(svg(t), encoding="utf-8")
        print("wrote", HERE / f"hero-{t}.svg")
