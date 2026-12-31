"""Rasterize the launcher's own ring and slash at Windows icon sizes."""
from math import hypot, atan2
from struct import pack


def _glyph(size):
    buf = bytearray()
    for i in reversed(range(size)):
        for j in range(size):
            sums = [0, 0, 0, 0]
            for sx in range(4):
                for sy in range(4):
                    x = (j + (sx+.5)/4) / size - .5
                    y = (i + (sy+.5)/4) / size - .5
                    if hypot(max(0., abs(x)-.34), max(0., abs(y)-.34)) > .16:
                        continue
                    ring = abs(hypot(x,y)-.292) <= .034 and not 1.56 < atan2(y,x) < 2.46
                    stroke = abs(x+.82*y) < .043 and abs(y) < .353
                    pixel = (201,231,127) if ring or stroke else (52,34,24)
                    for k, colour in enumerate(pixel):
                        sums[k] += colour
                    sums[3] += 1
            count = sums[3]
            buf.extend([c // max(1,count) for c in sums[:3]] + [round(count * 255 / 16)])
    return (pack("<IiiHHIIiiII", 40, size, size*2, 1, 32, 0, len(buf), 0, 0, 0, 0)
            + buf + bytes(((size + 31) // 32) * 4 * size))


def icon():
    sizes = (16, 24, 32, 48, 64)
    head = pack("<HHH", 0, 1, len(sizes))
    offset = len(head) + 16 * len(sizes)
    payload = bytearray()
    for size in sizes:
        data = _glyph(size)
        head += pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(data), offset + len(payload))
        payload.extend(data)
    return head + payload
