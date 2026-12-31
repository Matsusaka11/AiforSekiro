"""Build/check the local 1.06 Genichiro reflection event. No game process required."""

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import sys
import zlib


ROOT = Path(__file__).resolve().parent
EVENT_NAME = "m11_01_71_00.emevd"
OUTPUT = ROOT / "loop" / "event" / (EVENT_NAME + ".dcx")
CACHE = ROOT.parent / ".build" / "training-loop"
ORIGINAL_SHA = "5fdee1efa50575f26a463e3f23d81d541f4e96dc25abfb0322afe6d585d43ceb"
GAME_SHA = "637aca527538c0ec6e1f136c8ed66046e95dfbdbb1f51926e134d9916398b856"
STEAM_GAME = Path(os.environ.get("ProgramFiles(x86)", "")) / "Steam/steamapps/common/Sekiro"
GAME = Path(os.getenv("SEKIRO_GAME_DIR") or STEAM_GAME)
WOLF, GENICHIRO, TOMOE = 10000, 1110800, 1110801
ACTIVE, CHANGING, SECOND, DEFEATED = 11115809, 11115803, 11115802, 11110800
FIRST_ID = 11115874
HEAL_WOLF, HEAL_BOSS = 8000, 401000
HEADER = struct.Struct("<16q")
ENTRY = struct.Struct("<6q")
COMMAND = struct.Struct("<iiqqq")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def instruction(bank, index, fmt, *args):
    return bank, index, struct.pack("<" + fmt, *args)


def flag(group, number, enabled=True):
    return instruction(3, 0, "bB2xi", group, enabled, number)


def hp_test(entity, by_ratio):
    # AND_01, target, comparison, HP, count == 1. Same alignment as stock 4[02/14].
    if by_ratio:
        return instruction(4, 2, "i i i f i f", 1, entity, 3, 0.05, 0, 1.0)
    return instruction(4, 14, "i i i i i f", 1, entity, 5, 1, 0, 1.0)


def training_events(*, actors=(GENICHIRO,TOMOE), active=ACTIVE, defeated=DEFEATED, first_id=FIRST_ID):
    """Use the reflection's own start, transition and victory flags, never set them."""
    wait_all = instruction(0, 0, "BBBB", 0, 1, 1, 0)
    restart = instruction(1000, 4, "i", 1)
    end = instruction(1000, 4, "i", 0)
    enable = instruction(2004, 12, "ii", WOLF, 1)
    disable = instruction(2004, 12, "ii", WOLF, 0)
    heal = instruction(2004, 8, "ii", WOLF, HEAL_WOLF)
    # The vanilla transition explicitly disables immortality at the end of the cutscene.
    scripts = [
        [flag(0, active), enable, flag(0, active, False), disable, end],
        [flag(1, active), flag(1, SECOND), flag(1, defeated, False), wait_all, enable, end],
    ]
    for boss in actors:
        gate = [flag(1, active), flag(1, defeated, False)]
        if boss == actors[0]:
            gate += [flag(1, CHANGING, False), flag(1, SECOND, False)]
        else:
            gate += [flag(1, SECOND)]
        # Do not run during a cutscene or after the last health bar was consumed.
        gate.append(instruction(4, 37, "iiiiif", 1, boss, 2, 0, 0, 1.0))
        refill = instruction(2004, 8, "ii", boss, HEAL_BOSS)
        tail = [refill, instruction(1001, 1, "i", 3), restart]
        scripts.append(gate + [hp_test(boss, True), wait_all] + tail)
        scripts.append(gate + [hp_test(WOLF, False), wait_all, heal] + tail)
    return [(first_id + i, 1, script) for i, script in enumerate(scripts)]


def init(event_id):
    return instruction(2000, 0, "iii", 0, event_id, 0)


@dataclass
class Tables:
    entries: dict
    parameters: bytes
    trailer: bytes


def decode(raw, *, counts=None, full=False):
    """Keep stock parameter records, including offsets on zero-count events."""
    require(len(raw)>=144,"Truncated EVD header")
    require(raw[:12] == bytes.fromhex("4556440000ff01ffcd000000"), "Unexpected EVD format")
    require(len(raw) == struct.unpack_from("<I", raw, 12)[0], "Bad EVD length")
    n, ev, total, ins, unk, a, layers, b, params, c, links, d, size, data, strings, s = HEADER.unpack_from(raw, 16)
    require((unk,layers,links,strings)==(0,0,1,96) and 0<=params<=4096
            and (full or not params),"Unexpected auxiliary tables")
    valid = (1<=n<=256 and 1<=total<=8192) if full else (
        (14<=n<=20 and 747<=total<900) if counts is None else (n,total) in counts)
    require(valid and ev == 144 and ins == ev + ENTRY.size * n,
            "Unexpected event table")
    require(a == b == data == ins + COMMAND.size * total and c == data + size
            and d == c + params*32 and size>=0
            and s == d + 8 and s + strings == len(raw), "Bad section offsets")
    events = []
    cursor, payload, used = ins, data, 0
    entries = {}
    for i in range(n):
        eid, count, offset, param_count, param_offset, rest = ENTRY.unpack_from(raw, ev + i * ENTRY.size)
        empty = (param_count==0 and (param_offset==-1 or
                 (full and 0<=param_offset<=params*32 and param_offset%32==0)))
        require((empty or (full and param_count>0 and param_offset==used))
                and eid not in entries and ins+offset==cursor and 0<count<=(data-cursor)//COMMAND.size,
                "Bad event record")
        used += param_count*32
        require(used<=params*32,"Parameter table overflow")
        entries[eid] = (param_count,param_offset)
        commands = []
        for _ in range(count):
            bank, index, length, pos, layer = COMMAND.unpack_from(raw, cursor)
            require(layer == -1 and length >= 0 and pos == (payload - data if length else -1)
                    and payload + length <= c, "Bad instruction record")
            commands.append((bank, index, raw[payload:payload + length]))
            cursor += COMMAND.size
            payload += length
        events.append((eid, rest, commands))
    require(cursor == data and c-payload<16 and not any(raw[payload:c])
            and used==params*32, "Bad padding or parameter count")
    return events, Tables(entries,raw[c:d],raw[d:]) if full else raw[d:]


def encode(events, trailer):
    if isinstance(trailer,Tables):
        entries, params, trailer = trailer.entries, trailer.parameters, trailer.trailer
    else:
        entries, params = {},b""
    table, commands, payload = bytearray(), bytearray(), bytearray()
    for eid, rest, body in events:
        table.extend(ENTRY.pack(eid, len(body), len(commands), *entries.get(eid,(0,-1)), rest))
        for bank, index, args in body:
            commands.extend(COMMAND.pack(bank, index, len(args), len(payload) if args else -1, -1))
            payload.extend(args)
    payload.extend(bytes(-len(payload) % 16))
    ins = 144 + len(table)
    data = ins + len(commands)
    end = data + len(payload) + len(params)
    header = bytes.fromhex("4556440000ff01ffcd000000") + struct.pack("<I", end + len(trailer))
    header += HEADER.pack(len(events), 144, len(commands) // COMMAND.size, ins, 0, data, 0, data,
                          len(params)//32,end-len(params),1,end,len(payload),data,96,end+8)
    return header + table + commands + payload + params + trailer


def dcx_header(size, compressed_size):
    # Sekiro DFLT (the same DCX container used by both visual mods).
    return (bytes.fromhex("44435800000110000000001800000024000000440000004c44435300")
            + struct.pack(">II", size, compressed_size)
            + bytes.fromhex("4443500044464c540000002009000000000000000000000000000000000101004443410000000008"))


def build(original):
    require(hashlib.sha256(original).hexdigest() == ORIGINAL_SHA, "Unsupported original event")
    events, trailer = decode(original)
    require(encode(events, trailer) == original, "Original event did not round-trip")
    extra = training_events()
    events[0][2].extend(init(eid) for eid, _, _ in extra)
    raw = encode(events + extra, trailer)
    payload = zlib.compress(raw, 9)
    return dcx_header(len(raw), len(payload)) + payload


def verify(blob):
    require(76 < len(blob) < 65536, "Unexpected DCX length")
    dec = zlib.decompressobj()
    raw = dec.decompress(blob[76:], 65536)
    require(dec.eof and not dec.unused_data, "Truncated or oversized DCX payload")
    header = dcx_header(len(raw), len(blob) - 76)
    require(blob[:76] == header, "Bad DCX header")
    events, trailer = decode(raw)
    extra = training_events()
    require(events[14:] == extra, "Wrong loop instructions")
    roots = events[0][2]
    require(roots[14:] == [init(eid) for eid, _, _ in extra], "Wrong event registration")
    del roots[14:]
    original = encode(events[:14], trailer)
    require(hashlib.sha256(original).hexdigest() == ORIGINAL_SHA, "Stock events changed")
    require(zlib.decompress(build(original)[76:]) == raw, "Unexpected DCX content")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="rebuild from the extracted 1.06 file")
    args = parser.parse_args()
    with (GAME / "sekiro.exe").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == GAME_SHA, "Game differs from checked PC 1.06 build")
    if args.build:
        blob = build((CACHE / EVENT_NAME).read_bytes())
        verify(blob)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        if not OUTPUT.exists():
            with OUTPUT.open("xb") as f:
                f.write(blob)
        else:
            require(OUTPUT.read_bytes() == blob, "Different event exists. Back it up before rebuilding.")
    if __package__:
        from .reflection_loop import verify_package
    else:
        from reflection_loop import verify_package
    verify_package()
    verify(OUTPUT.read_bytes())
    print("PC 1.06 Genichiro reflection: 14 stock events preserved, 6 additional events checked.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, struct.error, zlib.error) as exc:
        sys.exit(str(exc))
