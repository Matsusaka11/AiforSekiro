"""PC 1.06 Reflection of Strength identities shared by events, reader and trainer.

One key per selectable battle. Each pair is (character entity, gauge name),
in phase order. A gauge can name more than one character or battle. No I/O.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fight:
    key: str
    title: str
    map_id: str
    active: int
    defeated: int
    actors: tuple[tuple[int, int], ...]
    # Some maps have a separate completion flag. We only observe these flags.
    completed: int | None = None
    kind: str = "single"

    @property
    def file(self):
        return self.map_id + ".emevd.dcx"

    @property
    def primary(self):
        return self.actors[0][0]

    @property
    def targets(self):
        return tuple(ch for ch,_ in self.actors)

    @property
    def finish(self):
        return (self.defeated,) if self.completed is None else (self.defeated, self.completed)

    @property
    def allies(self):
        # These characters don't own the gauge. Do not silently change the
        # primary opponent when a second ape appears or a monkey is captured.
        if self.kind=="pair":
            return (1700852,)
        if self.kind=="puzzle":
            return (2000801,2000802,2000803,2000804)
        return ()


ALL = (
    Fight("gyoubu", "鬼形部", "m11_00_50_80", 11105801, 11100800, ((1100800,905081),), 9701),
    Fight("butterfly", "幻影之蝶", "m10_00_50_90", 11005801, 11000800,
          ((1000800,905090),(1000810,905090)),kind="butterfly"),
    Fight("genichiro", "普通弦一郎", "m11_01_71_00", 11115809, 11110800,
          ((1110800,907100),(1110801,907110)),kind="castle"),
    Fight("monkeys", "观、闻、言三猿", "m20_00_12_60", 12005801, 12000800, ((2000800,901260),),kind="puzzle"),
    Fight("guardian_ape", "狮子猿", "m17_00_51_00", 11705801, 11700800, ((1700800,905100),),9704,"ape"),
    Fight("monk", "破戒僧（幻影）", "m15_00_50_00", 11505801, 11500800, ((1500800,905000),),9706),
    Fight("headless_ape", "无首狮子猿", "m17_00_51_01", 11705851, 11700850, ((1700850,905100),),kind="pair"),
    Fight("owl", "巨型忍者·枭", "m11_01_50_60", 11115851, 11110850, ((1110850,905060),),kind="owl"),
    Fight("father", "义父", "m10_00_50_60", 11000901, 11000900, ((1000900,905061),)),
    Fight("true_monk", "破戒僧（本体）", "m25_00_50_00", 12505951, 12500950, ((2500850,905000),)),
    Fight("dragon", "樱龙", "m25_00_52_00", 12505881, 12500880, ((2500800,905200),),kind="dragon"),
    Fight("demon", "怨恨之鬼", "m11_00_70_10", 11105901, 11100900, ((1100900,907021),)),
    Fight("emma", "永真", "m11_01_74_00", 11115901, 11110900, ((1110900,907400),),9715),
    Fight("isshin_ashina", "苇名一心", "m11_01_54_10", 11115921, 11110920, ((1110920,905401),),9716),
    Fight("tomoe", "巴流弦一郎（独立再战）", "m11_02_71_10", 11125831, 11120830, ((1120830,907110),)),
    Fight("sword_saint", "剑圣·苇名一心", "m11_02_54_00", 11125861, 11120860, ((1120860,905400),)),
    Fight("inner_genichiro", "心中的弦一郎", "m11_01_71_01", 11115809, 11110890,
          ((1110890,907103),(1110891,907103)),kind="castle"),
    Fight("inner_father", "心中的义父", "m10_00_50_61", 11000991, 11000990, ((1000990,905063),),9717),
    Fight("inner_isshin", "心中的一心", "m11_02_54_01", 11125861, 11120890, ((1120890,905403),)),
)

BY_KEY = {f.key:f for f in ALL}
BY_ENTITY = {ch:f for f in ALL for ch in f.targets}
BY_GAUGE = {gauge:tuple(ch for f in ALL for ch,name in f.actors if name==gauge)
            for fight in ALL for _,gauge in fight.actors}
if (len(ALL)!=len(BY_KEY) or len({f.file for f in ALL})!=len(ALL)
        or len(BY_ENTITY)!=sum(len(f.actors) for f in ALL)):
    raise ValueError("Duplicate encounter, map or character")
