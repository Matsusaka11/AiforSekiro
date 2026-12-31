"""Exercise the final packaged instructions and the original parameter tables."""

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import zlib

from . import loop_check as ev, reflection_loop as loops
from .reflections import ALL, BY_KEY
from .test_loop import PACKAGE, evaluate


@unittest.skipUnless((PACKAGE / "event").is_dir(), "requires the local 1.06 event package")
class Reflections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bodies = {}
        cls.original = {}
        for f in ALL:
            blob = (PACKAGE/"event"/f.file).read_bytes()
            raw = loops.verify(f,blob)
            events,tables = ev.decode(raw,full=True)
            packed,extended = ev.decode(zlib.decompress(blob[76:]),full=True)
            cls.bodies[f.key] = [body for _,_,body in packed[len(events):]]
            cls.original[f.key] = raw
            assert tables.parameters==extended.parameters

    def effects(self,key,extra=(),*,omit=(),wolf=2,hp=600,bars=1,individual=None):
        f = BY_KEY[key]
        flags = {f.active,*extra}-set(omit)
        health = {n:hp for n in (*f.targets,*f.allies)}
        health[ev.WOLF] = wolf
        health.update(individual or {})
        return [x for body in self.bodies[key][1 if f.kind!="castle" else 2:]
                for x in evaluate(body,flags,health,{n:bars for n in health})]

    def test_every_map_roundtrips_including_argument_tables_and_original_registrations(self):
        self.assertEqual(len(ALL),19)
        self.assertEqual(len({f.file for f in ALL}),19)
        self.assertEqual(loops.verify_package(PACKAGE),78)
        with TemporaryDirectory() as temp:
            root=Path(temp)
            stock=root/"stock"
            stock.mkdir()
            for f in ALL:
                (stock/(f.map_id+".emevd")).write_bytes(self.original[f.key])
            loops.assemble(stock,root/"loop")
            self.assertEqual(loops.verify_package(root/"loop"),78)
            alien = root/"loop"/"event"/BY_KEY["owl"].file
            alien.write_bytes((root/"loop"/"event"/BY_KEY["father"].file).read_bytes())
            with self.assertRaises(ValueError):
                loops.verify_package(root/"loop")
            with self.assertRaises(ValueError):
                loops.assemble(stock,root/"loop")

    def test_parameter_tampering_is_detected_even_when_map_still_decompresses(self):
        fight=BY_KEY["butterfly"]
        original=self.original[fight.key]
        n,off=ev.HEADER.unpack_from(original,16)[8:10]
        self.assertGreater(n,0)
        edited=bytearray(original)
        edited[off]+=1
        with self.assertRaises(ValueError):
            loops.build(fight,bytes(edited))
        raw=bytearray(zlib.decompress(loops.build(fight,original)[76:]))
        raw[ev.HEADER.unpack_from(raw,16)[9]] ^= 1
        data=zlib.compress(raw,9)
        with self.assertRaises(ValueError):
            loops.verify(fight,ev.dcx_header(len(raw),len(data))+data)

    def test_refills_stay_within_active_fight_and_damage_threshold(self):
        for f in ALL:
            k = f.key
            with self.subTest(boss=k):
                bars = {f.primary:1}
                healthy = {f.primary:10000}
                begin = self.bodies[k][0]
                self.assertFalse(evaluate(begin,set(),healthy,bars))
                self.assertEqual(evaluate(begin,{f.active},healthy,bars),[(12,10000,1)])
                # No training event starts a story, warps, overwrites an
                # event flag, or creates an enemy. Inspect the compiled bytes.
                for body in self.bodies[k]:
                    for bank,index,payload in body:
                        self.assertIn((bank,index),((3,0),(4,2),(4,14),(4,37),(0,0),
                                                     (1000,4),(1001,1),(2004,8),(2004,12)))
                        if bank==2004 and index==8:
                            actor,sp=struct.unpack("<ii",payload)
                            self.assertIn(actor,(ev.WOLF,*f.targets,*f.allies))
                            self.assertEqual(sp,8000 if actor==ev.WOLF else 401000)
                self.assertFalse(self.effects(k,hp=500))
                self.assertFalse(self.effects(k,wolf=1,hp=499,omit=[f.active]))
                for done in f.finish:
                    self.assertFalse(self.effects(k,[done],wolf=1,hp=499))
                for body in self.bodies[k][1 if f.kind!="castle" else 2:]:
                    self.assertEqual(body[-2:],[(1001,1,struct.pack("<i",3)),(1000,4,struct.pack("<i",1))])
                if f.kind not in ("dragon","puzzle"):
                    self.assertFalse(self.effects(k,wolf=1,hp=499,bars=0))
                healed = self.effects(k,wolf=1)
                self.assertEqual(healed.count((8,10000,8000)),1)
                if f.kind!="puzzle":
                    self.assertIn((8,f.primary,401000),healed)
                    self.assertEqual(self.effects(k,hp=499),[(8,f.primary,401000)])

    def test_switches_and_intervals(self):
        for name in ("genichiro","inner_genichiro"):
            f = BY_KEY[name]
            self.assertFalse(self.effects(name,[11115803],wolf=1,hp=1))
            self.assertEqual(self.effects(name,[11115803,11115802],hp=499),[(8,f.targets[1],401000)])
            self.assertEqual(evaluate(self.bodies[name][1],{f.active,11115802},{},{}),[(12,10000,1)])
        for name,before,after,actor in (("butterfly",11005641,11005802,1000810),
                     ("owl",11115853,11115852,1110850),("guardian_ape",11700810,11705802,1700800)):
            self.assertFalse(self.effects(name,[before],wolf=1,hp=100))
            self.assertEqual(self.effects(name,[before,after],hp=100),[(8,actor,401000)])

    def test_two_apes_and_puzzle_keep_individual_alive_states(self):
        self.assertNotIn((8,1700852,401000),self.effects("headless_ape",wolf=1))
        self.assertIn((8,1700852,401000),self.effects("headless_ape",[11705880],wolf=1))
        self.assertFalse(self.effects("headless_ape",[11705880],individual={1700852:0}))
        self.assertEqual(self.effects("monkeys",individual={2000800:20,2000801:0,2000802:20}),
                         [(8,2000802,401000)])
        actions=self.effects("monkeys",wolf=1,individual={2000801:0,2000803:0})
        self.assertEqual({a for _,a,_ in actions},{10000,2000802,2000804})
        self.assertFalse(self.effects("dragon",wolf=1,hp=0,bars=0))
        self.assertIn((8,2500800,401000),self.effects("dragon",wolf=1,bars=0))
