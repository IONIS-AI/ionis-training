"""One SVG of M2's daily curves from receivers.py's result.json: noise and SNR by local solar hour, rural and suburban receivers, a row for each band.

    python -m ionis_m2.plot result.json out.svg
"""
import json
import statistics
import sys

INK, MUTED, GRID, ONE, MIDDLE = "#0b0b0b", "#52514e", "#e4e3df", "#a9a8a3", "#2a78d6"
W, H, PAD_L, PAD_T, GAP_X, GAP_Y = 230, 150, 60, 122, 50, 78
COLUMNS = (("rural", "rms", "Rural: noise"), ("rural", "snr", "Rural: SNR on its own paths"), ("suburban", "rms", "Suburban: noise"), ("suburban", "snr", "Suburban: SNR on its own paths"))


def middle(curves):
    """Each hour's median over the curves, None unless every one has a value there."""
    return [statistics.median(v) if None not in v else None for v in zip(*curves)]


def line(px, py, values, colour, width):
    d, pen = "", "M"
    for h, v in enumerate(values):
        if v is None:
            pen = "M"
            continue
        d, pen = d + f"{pen}{px(h):.1f},{py(v):.1f}", "L"
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'


def main(source, target):
    bands, body = json.load(open(source))["bands"], []
    for row, (name, band) in enumerate(bands.items()):
        curves = {(c, m): [r[m]["curve_db"] for r in band["receivers"] if r["class"] == c] for c, m, _ in COLUMNS}
        most = max(abs(v) for cs in curves.values() for c in cs for v in c if v is not None)          # one scale for the row
        top = 5 * (int(most // 5) + 1)
        step = 5 if top <= 15 else 10
        y = PAD_T + row * (H + GAP_Y)
        for col, (cls, m, title) in enumerate(COLUMNS):
            x, cs = PAD_L + col * (W + GAP_X), curves[cls, m]
            px, py = (lambda h, x=x: x + (h + .5) / 24 * W), (lambda v, y=y: y + H / 2 - v / top * H / 2)
            body.append(f'<text x="{x}" y="{y - 10}" class="t">{name}. {title}</text>')
            for v in range(-(top // step) * step, top + 1, step):
                body.append(f'<line x1="{x}" x2="{x + W}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{MUTED if v == 0 else GRID}" stroke-width="{.8 if v == 0 else 1}"/>'
                            f'<text x="{x - 6}" y="{py(v) + 4:.1f}" class="a" text-anchor="end">{v:+d}</text>'.replace("+0<", "0<"))
            body += [f'<text x="{x + h / 24 * W:.1f}" y="{y + H + 16}" class="a" text-anchor="middle">{h}</text>' for h in range(0, 25, 6)]
            body += [line(px, py, c, ONE, 1.3) for c in cs]
            if cls == "rural":
                body.append(line(px, py, middle(cs), MIDDLE, 2.6))
            note = f"{len(cs)} receivers" if cls == "rural" else f"{len(cs)} receivers (rung B): too few to judge"
            body.append(f'<text x="{x + W}" y="{y + H + 32}" class="a" text-anchor="end">{note}</text>')
    width, height = PAD_L + 4 * W + 3 * GAP_X + 24, PAD_T + len(bands) * (H + GAP_Y)
    x = PAD_L
    head = (f'<text x="{x}" y="28" class="h">Receiver noise and SNR through the day, October 2025</text>'
            f'<text x="{x}" y="46" class="a">By local solar hour, in dB. Noise (rms_level) is from each receiver\'s own month median.</text>'
            f'<text x="{x}" y="61" class="a">SNR, less the stated transmit power, is from each path\'s month median, over decoded WSPR-2 signals only:'
            f' weak ones are lost, so its swing is understated.</text>'
            f'<line x1="{x}" x2="{x + 22}" y1="80" y2="80" stroke="{ONE}" stroke-width="1.3"/><text x="{x + 28}" y="84" class="a">one receiver</text>'
            f'<line x1="{x + 120}" x2="{x + 142}" y1="80" y2="80" stroke="{MIDDLE}" stroke-width="2.6"/><text x="{x + 148}" y="84" class="a">median of the rural receivers, where all have a value</text>')
    open(target, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
                            f'<style>text{{font-family:Helvetica,Arial,sans-serif;fill:{INK}}}.t{{font-size:13px;font-weight:600}}.a{{font-size:11px;fill:{MUTED}}}.h{{font-size:17px;font-weight:600}}</style>'
                            f'<rect width="{width}" height="{height}" fill="#fff"/>{head}{"".join(body)}</svg>')


if __name__ == "__main__":
    main(*sys.argv[1:])
