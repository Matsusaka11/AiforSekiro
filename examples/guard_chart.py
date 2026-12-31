"""Render the public timing plot directly from the fifth fight's numeric excerpt."""
import argparse

from .replay import HERE, SECOND, load_excerpt

DEST = HERE.parent / "docs/media/guard-timing.svg"
LEFT, RIGHT = 229, 1077
BLUE, MINT, GOLD = "#8DBDFF", "#46E0BA", "#FFC677"


def x(ns):
    return LEFT + (RIGHT - LEFT) * int(ns) / (8 * SECOND)


def render():
    rows, inputs = load_excerpt()
    visible = [row for row in rows if int(row["time_ns"]) >= 0]
    holds = [r for r in inputs if r["fight"] == "5" and r["action"] == "guard"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="452" viewBox="0 0 1120 452"'
           ' role="img" aria-labelledby="title desc">',
           '<title id="title">Emma, fight 5. Guard scores, alerts and recorded inputs.</title>',
           '<desc id="desc">The shared model raised three alerts. The specialist controlled '
           'the guard and raised five alerts. The last row shows five actual holds.</desc>',
           '<rect width="1120" height="452" fill="#101D2E" rx="16"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="#F5F8FC">']
    put = out.append

    def label(cx, cy, text, size=17, color="#AFBFD3", anchor="start", weight=400):
        put(f'<text x="{cx}" y="{cy}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    label(35, 47, "Guard timing", 29, "#FFFFFF", weight=700)
    label(257, 46, "Emma   /   Fight 05", 20)
    label(RIGHT, 46, f"145–153 s     ·     {len(visible)} frames", 18, anchor="end")
    put('<path d="M35 70H1084 M35 394H1084" stroke="#37495F"/>')
    for sec in range(9):
        pos = int(x(sec * SECOND))
        put(f'<path d="M{pos} 94V347" stroke="#2A3C52"/>')
        label(pos, 375, f"{sec} s", 16, anchor="middle")

    for key, name, top, cutoff, color in (
            ("shared", "Shared", 96, .76, BLUE),
            ("specialist", "Specialist", 210, .69, MINT)):
        floor = top + 85
        alerts = [r for r in visible if r[key + "_alert"] == "1"]
        label(35, top + 36, name, 22, color, weight=700)
        label(35, top + 62, f"{len(alerts)} alerts")
        put(f'<path d="M{LEFT} {floor}H{RIGHT}" stroke="#415068"/>')
        limit = floor - 85 * cutoff
        label(213, round(limit + 5), f"{cutoff:.2f}", 15, anchor="end")
        put(f'<path d="M{LEFT} {limit:.1f}H{RIGHT}" stroke="#8194A9" stroke-dasharray="5 6"/>')
        points = [(x(row["time_ns"]), floor - 85 * float(row[key])) for row in visible]
        trace = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        put(f'<path d="M{trace} V{floor} H{points[0][0]:.2f}Z" fill="{color}" opacity=".13"/>')
        put(f'<polyline points="{trace}" stroke="{color}" stroke-width="2.5" '
            'stroke-linejoin="round" stroke-linecap="round" fill="none"/>')
        for row in alerts:
            cx, cy = x(row["time_ns"]), floor - 85 * float(row[key])
            put(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="5.4" stroke="#FFFFFF" '
                f'stroke-width="2.4" fill="{color}"/>')

    label(35, 341, "Guard held", 21, GOLD, weight=600)
    put(f'<path d="M{LEFT} 334H{RIGHT}" stroke="#394B60" stroke-width="3"/>')
    for hold in holds:
        a, b = x(hold["press_ns"]), x(hold["release_ns"])
        put(f'<rect x="{a:.2f}" y="326" width="{b-a:.2f}" height="16" rx="3" fill="{GOLD}"/>')
    put('<path d="M35 423h32" stroke="#B2C6D9" stroke-width="2" stroke-dasharray="5 4"/>')
    label(78, 429, "Threshold")
    put('<circle cx="220" cy="423" r="5" stroke="white" stroke-width="2" fill="#60758D"/>')
    label(235, 429, "New alert")
    put(f'<rect x="365" y="417" width="21" height="12" rx="2" fill="{GOLD}"/>')
    label(398, 429, "Recorded input")
    label(RIGHT, 429, "Only the specialist controlled guard", 16, anchor="end")
    put("</g></svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if render() != DEST.read_text(encoding="utf-8"):
            parser.error("The plot differs from the numerical sample. Run python -m examples.guard_chart.")
    else:
        DEST.write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
