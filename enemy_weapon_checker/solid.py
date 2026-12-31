"""Generate the solid magenta BC1 texture for the enemy weapon surfaces."""
import struct
import sys
from pathlib import Path


def purple_dds():
    side = 16
    levels = side.bit_length()
    header = [124, 0xA1007, side, side, side * side // 2, 0, levels, *([0] * 11),
              32, 4, int.from_bytes(b"DXT1", "little"), *([0] * 5), 0x401008, 0, 0, 0, 0]
    block = struct.pack("<HHI", 0xF81F, 0, 0)
    return (b"DDS " + struct.pack("<31I", *header)
            + b"".join(block * max(1, (side >> level)//4)**2 for level in range(levels)))


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(purple_dds())
