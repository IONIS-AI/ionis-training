"""One SVG of M1's curves from midday.py's result.json: by UTC, by solar time, and each distance's share of the candidates.

    python -m ionis_m1.plot result.json out.svg
"""

import json
import sys

from .midday import LABELS

COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#c9a100", "#d1477a")
W, H, PAD_L, PAD_T, GAP_X, GAP_Y = 300, 170, 52, 78, 62, 92
MONTHS = (("silver-2025-01", "January 2025"), ("silver-2026-01", "January 2026"))


def _panel(x, y, title, axis, lines, band):
    """Lines of 24 hourly values (None leaves a gap), each at its hour's middle, over a shaded midday window."""
    top = max(v for _, _, vs, _ in lines for v in vs if v is not None) * 1.08
    px, py = (lambda h: x + (h + 0.5) / 24 * W), (lambda v: y + H - v / top * H)
    step = next(s for s in (1, 2, 5, 10, 20, 25) if top / s <= 6)
    out = [f'<rect x="{x + band[0] / 24 * W:.1f}" y="{y}" width="{(band[1] - band[0]) / 24 * W:.1f}" height="{H}" fill="#efede6"/>',
           f'<text x="{x}" y="{y - 12}" class="t">{title}</text>', f'<text x="{x + W / 2}" y="{y + H + 32}" class="a" text-anchor="middle">{axis}</text>']
    for v in range(0, int(top) + 1, step):
        out.append(f'<line x1="{x}" x2="{x + W}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#ddd"/><text x="{x - 6}" y="{py(v) + 4:.1f}" class="a" text-anchor="end">{v} %</text>')
    out += [f'<text x="{x + h / 24 * W:.1f}" y="{y + H + 16}" class="a" text-anchor="middle">{h}</text>' for h in range(0, 25, 6)]
    for _, colour, vs, dash in lines:
        d, pen = "", "M"
        for h, v in enumerate(vs):
            if v is None:
                pen = "M"
                continue
            d, pen = d + f"{pen}{px(h):.1f},{py(v):.1f}", "L"
        out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2"{" stroke-dasharray=\"5 4\"" if dash else ""}/>')
    return out


def _legend(x, y, items):
    out = []
    for label, colour, _, dash in items:
        out.append(f'<line x1="{x}" x2="{x + 20}" y1="{y - 4}" y2="{y - 4}" stroke="{colour}" stroke-width="2"{" stroke-dasharray=\"5 4\"" if dash else ""}/><text x="{x + 25}" y="{y}" class="a">{label}</text>')
        x += 45 + 6.4 * len(label)
    return out


def main(source, target):
    runs, body, row = json.load(open(source))["runs"], [], 0
    for band in (10, 80):
        for name, month in MONTHS:
            r = runs[f"{name}, {band} m, as the study"]
            y = PAD_T + row * (H + GAP_Y)
            utc = [("all candidates", "#222", r["by_utc"]["by_hour_pct"], False), ("fixed mix", "#777", r["fixed_mix"]["by_hour_pct"], True)]
            many = lambda key: [(f"{k} km", COLOURS[i], key(k), False) for i, k in enumerate(LABELS[band])]
            solar = many(lambda k: [v if n >= 1000 else None for v, n in zip(*(r["by_solar"][f"{k} km, all"][f] for f in ("by_hour_pct", "by_hour_candidates")))])
            share = many(lambda k: r["candidate_share_by_utc_pct"][k])
            for i, p in enumerate((("share heard, by UTC", "hour, UTC", utc, (12, 14)), ("share heard, by distance", "solar hour at the path's midpoint", solar, (11, 13)),
                                   ("share of candidates, by distance", "hour, UTC", share, (12, 14)))):
                body += _panel(PAD_L + i * (W + GAP_X), y, f"{band} m, {month}: {p[0]}", *p[1:])
            body += _legend(PAD_L, y + H + 52, utc) + _legend(PAD_L + W + GAP_X, y + H + 52, solar)
            row += 1
    width, height = PAD_L + 3 * W + 2 * GAP_X + 110, PAD_T + row * (H + GAP_Y)
    open(target, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
                            '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222}.t{font-size:13px;font-weight:600}.a{font-size:11px;fill:#555}.h{font-size:17px;font-weight:600}</style>'
                            f'<rect width="{width}" height="{height}" fill="#fff"/><text x="{PAD_L}" y="30" class="h">Share of candidate pairs heard, WSPR at 23 dBm (midday shaded)</text>'
                            + "".join(body) + "</svg>")


if __name__ == "__main__":
    main(*sys.argv[1:])
