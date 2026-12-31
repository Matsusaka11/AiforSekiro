"""Inspect the packaged instructions independently of the generator's control flow."""

import struct
import unittest
import zlib

if __package__:
    from . import loop_check as mod
    from portable.prepare import active_cache
    cache = active_cache()
    PACKAGE = cache / "loop" if cache else mod.OUTPUT.parent.parent
else:
    import loop_check as mod
    PACKAGE = mod.OUTPUT.parent.parent


def evaluate(body, flags, hp, bars):
    """Evaluate one pass until the first unsatisfied wait. No game simulation."""
    effects = []
    ready = True
    any_ready = False
    for bank, index, raw in body:
        if (bank, index) == (3, 0):
            group, on, flag = struct.unpack("<bB2xi", raw)
            passed = (flag in flags) == bool(on)
            if group == 0:
                if not passed:
                    break
            elif group==-1:
                any_ready |= passed
            else:
                assert group==1
                ready &= passed
        elif (bank, index) in ((4, 2), (4, 14), (4, 37)):
            fmt = "<iiifif" if index == 2 else "<iiiiif"
            group, entity, compare, target, op, count = struct.unpack(fmt, raw)
            assert (group, op, count) == (1, 0, 1.)
            value = bars.get(entity, 0) if index == 37 else hp.get(entity, 0)
            if index == 2:
                value = struct.unpack("<f", struct.pack("<f", value / 10000))[0]
            ready &= {2: value > target, 3: value < target, 5: value <= target}[compare]
        elif (bank, index) == (0, 0):
            group = struct.unpack("<bbbb",raw)
            assert group in ((0,1,1,0),(0,1,-1,0))
            if not (ready if group[2]==1 else any_ready):
                break
            ready,any_ready = True,False
        elif (bank, index) in ((2004, 8), (2004, 12)):
            effects.append((index, *struct.unpack("<ii", raw)))
        elif (bank, index) in ((1000, 4), (1001, 1)):
            break
        else:
            raise AssertionError((bank, index))
    return effects


@unittest.skipUnless((PACKAGE / "event").is_dir(), "requires the local 1.06 event package")
class LoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = (PACKAGE / "event" / mod.OUTPUT.name).read_bytes()
        mod.verify(cls.blob)
        cls.events = mod.decode(zlib.decompress(cls.blob[76:]))[0]

    def effects(self, flags, wolf=800, boss=10000, bars=1):
        hp = {10000: wolf, 1110800: boss, 1110801: boss}
        return [action for _, _, body in self.events[16:]
                for action in evaluate(body, flags, hp, {1110800: bars, 1110801: bars})]

    def test_threshold_and_stage(self):
        for flags, boss in [({11115809}, 1110800), ({11115809, 11115803, 11115802}, 1110801)]:
            self.assertEqual(self.effects(flags, boss=500), [])
            self.assertEqual(self.effects(flags, boss=499), [(8, boss, 401000)])
            self.assertEqual(self.effects(flags, wolf=2), [])
            self.assertEqual(self.effects(flags, wolf=1), [(8, 10000, 8000), (8, boss, 401000)])
            self.assertEqual(self.effects(flags, wolf=1, boss=1, bars=0), [])
            self.assertEqual(self.effects(flags | {11110800}, wolf=1, boss=1), [])

    def test_transition_and_exit(self):
        for flags in [set(), {11115809, 11115803}, {11115803, 11115802}]:
            self.assertEqual(self.effects(flags, wolf=1, boss=1), [])
        self.assertEqual(evaluate(self.events[14][2], {11115809}, {}, {}), [(12, 10000, 1)])
        self.assertEqual(evaluate(self.events[14][2][2:], set(), {}, {}), [(12, 10000, 0)])
        self.assertEqual(evaluate(self.events[15][2], {11115809, 11115802}, {}, {}), [(12, 10000, 1)])

    def test_no_flag_writes_and_bounded_retries(self):
        for _, _, script in self.events[14:]:
            self.assertFalse(any(bank == 2003 for bank, _, _ in script))
        for _, _, script in self.events[16:]:
            self.assertEqual(script[-2:], [(1001, 1, struct.pack("<i", 3)), (1000, 4, struct.pack("<i", 1))])

    def test_reject_damaged_files(self):
        for bad in (self.blob[:-4], self.blob + b"!", bytes(76) + self.blob[76:]):
            with self.assertRaises((ValueError, zlib.error)):
                mod.verify(bad)


if __name__ == "__main__":
    unittest.main()
