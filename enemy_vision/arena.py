"""Combat geometry. Only the castle rooftop has calibrated edges."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt


from .encounters import GENICHIRO as TARGET, MONK, BY_ENTITY, key


PROFILE = "genichiro-rooftop-1"
MIBU_PROFILE = "mibu-relative-1"


def profile(target):
    if target==TARGET:
        return PROFILE
    return MIBU_PROFILE if target==MONK else f"{key(target)}-relative-1"


BACK = 3.2  # Assumed space behind Wolf for a locked camera, in world units.
ESCAPE_STEP = 1.5  # Same nominal reach as the existing forward step landing check.
S = sqrt(.5)
# Inward unit normals and lower bounds. Reproduce from the twelve earlier
# fights with exploration_study.calibrate(). Two corners have flat truncations.
NORMALS = ((S, S), (-S, -S), (-S, S), (S, -S), (-1., 0.), (0., -1.))
BOUNDS = (77.166, -105.249, 235.202, -258.465, 95.452, -253.274)
MOVES = {"W": (1., 0.), "A": (0., -1.), "D": (0., 1.),
         "WA": (S, -S), "WD": (S, S), "S": (-1., 0.),
         "SA": (-S, -S), "SD": (-S, S)}


def margins(x, z):
    return tuple(nx*x+nz*z-b for (nx, nz), b in zip(NORMALS, BOUNDS))


@dataclass(frozen=True)
class View:
    x: float
    z: float
    fx: float
    fz: float
    distance: float
    clearance: float | None
    back: float | None
    forecast: float | None
    edge: int | None
    # Absolute height is useful for matching traversed ground on other maps.
    y: float | None = None
    enemy_y: float | None = None
    velocity: tuple | None = None
    target: int | None = None

    def risk(self, leaving=False):
        if self.clearance is None:
            return False
        # Different entry and exit thresholds prevent bouncing near a threshold.
        if leaving:
            return self.clearance < 2.1 or self.back < .5 or self.forecast < 1.7
        return self.clearance < 1.4 or self.back < 0. or self.forecast < 1.1

    def project(self, move, step=.75):
        """Counterfactual short straight step, holding the camera heading fixed."""
        if self.clearance is None:
            return None,None
        forward, right = MOVES[move]
        dx = self.fx*forward+self.fz*right
        dz = self.fz*forward-self.fx*right
        x, z = self.x+step*dx, self.z+step*dz
        return min(margins(x, z)), min(margins(x-BACK*self.fx, z-BACK*self.fz))

    def steer(self, preferred=None, avoid=None, *, step=.75):
        """Choose an inward move. Never walk straight through a close opponent."""
        if self.clearance is None:
            return None
        choices = []
        for move, (forward, _) in MOVES.items():
            if move == avoid or (forward == 1 and self.distance < 2.5):
                continue
            d, b = self.project(move, step)
            gain, room = d-self.clearance, b-self.back
            if gain < .05 or room < 0.:
                continue
            score = gain + .6*room
            if self.distance < 1.25 and forward > 0:
                score -= .2
            if move == preferred:
                score += .12
            choices.append((score, move))
        return max(choices)[1] if choices else None


def locate(target, wolf, enemy, velocity=None):
    """Y is vertical. Only the calibrated target uses the rooftop boundary model."""
    if target not in BY_ENTITY or not all(map(isfinite, (*wolf, *enemy))):
        return None
    x, y, z = wolf
    ex, ey, ez = enemy
    distance = hypot(ex-x, ez-z)
    if distance < .35:
        return None
    fx, fz = (ex-x)/distance, (ez-z)/distance
    if target!=TARGET:
        if distance>35. or abs(ey-y)>8.:
            return None
        speed = tuple(velocity) if velocity is not None and all(map(isfinite,velocity)) else None
        return View(x,z,fx,fz,distance,None,None,None,None,y,ey,speed,target)
    d = margins(x, z)
    if (not 53.6 <= y <= 54.75 or not 53.5 <= ey <= 59.
            or min(d) < -.8 or min(margins(ex, ez)) < -.8):
        return None
    back = min(margins(x-BACK*fx, z-BACK*fz))
    future = min(d)
    if velocity is not None and all(map(isfinite, velocity)):
        vx, _, vz = velocity
        seconds = min(.25, 1.2/max(.01, hypot(vx, vz)))
        future = min(margins(x+vx*seconds, z+vz*seconds))
    return View(x, z, fx, fz, distance, min(d), back, future, d.index(min(d)))
