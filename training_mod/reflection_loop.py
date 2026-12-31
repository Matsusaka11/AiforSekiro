"""One package for every PC 1.06 reflection. Only reads cached source maps.

The original EMEVD instruction lists, argument replacements and string table
round-trip exactly. The only stock event we extend is the constructor (0).
No player input, process access, flag writes, teleport or map modification at
runtime. The game runs only the events for the loaded reflection.
"""

import argparse
import hashlib
from pathlib import Path
import struct
import zlib

if __package__:
    from . import loop_check as ev
    from .reflections import ALL, BY_KEY
else:
    import loop_check as ev
    from reflections import ALL, BY_KEY

ROOT = ev.ROOT
PACKAGE = ROOT/"loop"
SOURCES = ev.CACHE/"audit106"
HASHES = ROOT/"reflections-106.sha256"
# Map-specific unused ranges. The two existing packages keep their audited IDs.
BASE = dict(gyoubu=11105700, butterfly=11005700, genichiro=11115874, monkeys=12005770,
            guardian_ape=11705700, monk=11505874, headless_ape=11705710,
            owl=11115700, father=11005710, true_monk=12505740, dragon=12505750,
            demon=11105710, emma=11115710, isshin_ashina=11115730, tomoe=11125710,
            sword_saint=11125720, inner_genichiro=11115740, inner_father=11005720,
            inner_isshin=11125740)

ins, flag, require = ev.instruction, ev.flag, ev.require
WAIT = ins(0,0,"bbbb",0,1,1,0)
ANY = ins(0,0,"bbbb",0,1,-1,0)
END = ins(1000,4,"i",0)
RESTART = ins(1000,4,"i",1)
DELAY = ins(1001,1,"i",3)
HEAL = ins(2004,8,"ii",ev.WOLF,ev.HEAL_WOLF)
ENABLE = ins(2004,12,"ii",ev.WOLF,1)
DISABLE = ins(2004,12,"ii",ev.WOLF,0)


def hashes():
    pairs = [line.split() for line in HASHES.read_text("ascii").splitlines()]
    require(len(pairs)==len(ALL) and {name for _,name in pairs}=={f.map_id+".emevd" for f in ALL},
            "Incomplete PC 1.06 reflection fingerprints")
    return {name.split(".")[0]:digest for digest,name in pairs}


def _positive(entity, *, bars=False):
    return ins(4,37 if bars else 14,"iiiiif",1,entity,2,0,0,1.)


def _gates(f):
    # A battle may continue after the original health bar disappears. Both
    # sides of a transition are explicit, so no heal targets the outgoing actor.
    if f.kind=="butterfly":
        return ((f.primary,[flag(1,11005641,False)]),
                (f.targets[1],[flag(1,11005802)]))
    if f.kind=="owl":
        return ((f.primary,[flag(1,11115853,False)]),
                (f.primary,[flag(1,11115852)]))
    if f.kind=="ape":
        return ((f.primary,[flag(1,11700810,False)]),
                (f.primary,[flag(1,11705802)]))
    return ((f.primary,[]),)


def scripts(f):
    start = BASE[f.key]
    if f.kind=="castle":
        # Both Genichiros explicitly undo Wolf's immortality in their movie.
        # The existing post-movie rearm event is needed for both.
        return ev.training_events(actors=f.targets,active=f.active,
                                  defeated=f.defeated,first_id=start)
    open_gate = [flag(1,f.active),*(flag(1,n,False) for n in f.finish)]
    release = [flag(-1,f.active,False),*(flag(-1,n) for n in f.finish)]
    # Some fights (notably the puzzle) have a proxy gauge rather than a
    # normal deathblow count. Don't require a deathblow pip on these actors.
    lives = f.kind not in ("puzzle","dragon")
    initial = [_positive(f.primary,bars=lives)]
    bodies = [open_gate+initial+[WAIT,ENABLE]+release+[ANY,DISABLE,END]]
    for target,stage in _gates(f):
        gate = open_gate+stage+[_positive(target,bars=lives)]
        if f.key!="monk" and lives:
            gate.append(_positive(target))
        if f.kind=="puzzle":
            # The shared HP bar is the capture counter. Never roll back its
            # progress or resurrect a captured monkey. Live actors heal below.
            bodies.append(gate+[ev.hp_test(ev.WOLF,False),WAIT,HEAL,DELAY,RESTART])
            continue
        tail = [ins(2004,8,"ii",target,ev.HEAL_BOSS),DELAY,RESTART]
        bodies.append(gate+[ev.hp_test(target,True),WAIT]+tail)
        bodies.append(gate+[ev.hp_test(ev.WOLF,False),WAIT,HEAL]+tail)
    for target in f.allies:
        gate = open_gate+[_positive(f.primary,bars=lives),_positive(target)]
        if f.kind=="pair":
            # The stock summon event completes only after its entrance.
            gate += [flag(1,11705880)]
        tail = [ins(2004,8,"ii",target,ev.HEAL_BOSS),DELAY,RESTART]
        bodies.append(gate+[ev.hp_test(target,True),WAIT]+tail)
        # Keep these observers ahead of the script that heals Wolf.
        bodies.insert(1,gate+[ev.hp_test(ev.WOLF,False),WAIT]+tail)
    return [(start+i,1,body) for i,body in enumerate(bodies)]


def _inspect(f,raw,events,tables,expected):
    require(hashlib.sha256(raw).hexdigest()==expected,"Wrong original map "+f.map_id)
    require(events[0][0]==0 and tables.entries[0][0]==0,"Unexpected map constructor")
    stock = [cmd for _,_,body in events for cmd in body]
    visible = {(actor,name) for bank,k,p in stock if (bank,k)==(2003,11)
               for on,actor,slot,name in [struct.unpack("<4i",p)] if on and slot==0}
    # The dragon map retains an unrelated true-monk event in its original
    # scripts. The active reflection, not every dormant declaration, owns HP.
    expected_gauges = set(f.actors)
    if f.kind=="dragon":
        expected_gauges.update(BY_KEY["true_monk"].actors)
    require(visible==expected_gauges,"Gauge map mismatch "+f.map_id)
    for n in (f.active,*f.finish):
        require(ins(2003,2,"ii",n,1) in stock,"Missing stock battle flag "+str(n))
    for target in f.allies:
        require(struct.pack("<i",target) in raw,"Missing secondary actor")
    for eid,_,body in scripts(f):
        require(struct.pack("<i",eid) not in raw,"Training event ID collides with stock "+str(eid))
        for bank,k,p in body:
            if (bank,k)==(3,0):
                n = struct.unpack_from("<i",p,4)[0]
                require(struct.pack("<i",n) in raw,"Missing stage source "+str(n))
            require(bank!=2003,"Practice events cannot set story flags or draw gauges")


def patched(f,original,expected):
    events,tables = ev.decode(original,full=True)
    _inspect(f,original,events,tables,expected)
    require(ev.encode(events,tables)==original,"Source did not round-trip")
    extra = scripts(f)
    events[0][2].extend(ev.init(eid) for eid,_,_ in extra)
    return ev.encode(events+extra,tables)


def build(f,original,expected=None):
    raw = patched(f,original,expected or hashes()[f.map_id])
    payload = zlib.compress(raw,9)
    return ev.dcx_header(len(raw),len(payload))+payload


def verify(f,blob,expected=None):
    """Remove our registrations and verify the original, then reconstruct all bytes."""
    require(76<len(blob)<262144,"Unexpected map size")
    stream = zlib.decompressobj()
    raw = stream.decompress(blob[76:],262144)
    require(stream.eof and not stream.unused_data and not stream.unconsumed_tail
            and blob[:76]==ev.dcx_header(len(raw),len(blob)-76),"Invalid reflection DCX")
    events,tables = ev.decode(raw,full=True)
    extra = scripts(f)
    n = len(extra)
    require(events[-n:]==extra and events[0][2][-n:]==[ev.init(eid) for eid,_,_ in extra],
            "Unexpected practice code "+f.map_id)
    del events[0][2][-n:]
    original = ev.encode(events[:-n],tables)
    require(patched(f,original,expected or hashes()[f.map_id])==raw,"Modified event table")
    return original


def verify_package(package=PACKAGE,*,game=False):
    if game:
        with (ev.GAME/"sekiro.exe").open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==ev.GAME_SHA,"Wrong PC 1.06 executable")
    original = hashes()
    files = {Path("event")/f.file for f in ALL}
    require(not package.is_symlink() and {p.relative_to(package) for p in package.rglob("*") if p.is_file()}==files,
            "Unexpected or missing reflection event files")
    ids = set()
    for f in ALL:
        path = package/"event"/f.file
        require(path.resolve().is_relative_to(package.resolve()),"Linked map outside practice package")
        verify(f,path.read_bytes(),original[f.map_id])
        for eid,_,_ in scripts(f):
            require(eid not in ids,"Duplicate practice event")
            ids.add(eid)
    return len(ids)


def assemble(source=SOURCES,package=PACKAGE):
    original = hashes()
    pending = {}
    for f in ALL:
        path = package/"event"/f.file
        raw = (source/(f.map_id+".emevd")).read_bytes()
        data = build(f,raw,original[f.map_id])
        require(verify(f,data,original[f.map_id])==raw,"Could not verify generated event")
        if path.exists():
            require(verify(f,path.read_bytes(),original[f.map_id])==raw,
                    "Different map already exists "+str(path))
        else:
            pending[path] = data
    (package/"event").mkdir(parents=True,exist_ok=True)
    for path,data in pending.items():
        require(path.resolve().is_relative_to(package.resolve()),"Unexpected output path")
        with path.open("xb") as out:
            out.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--list",action="store_true")
    args = parser.parse_args()
    if args.build:
        assemble()
    count = verify_package(game=True)
    if args.list:
        for f in ALL:
            print(f"{f.key:<18} {f.map_id} {f.title} {f.targets}")
    print(f"PC 1.06: {len(ALL)} reflections, {count} practice events. All original maps verified.")


if __name__=="__main__":
    main()
