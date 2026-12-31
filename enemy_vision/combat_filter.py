"""Stateless HUD visibility check for a 16:9 reflection client image."""

import numpy as np


def combat_visible(bgr: np.ndarray) -> bool:
    """Require combat UI at both ends of the screen, independent of remaining HP.

    The equipment menu redraws the player's status higher up. During a fade the
    boss HUD may still be visible, so neither end alone confirms a combat frame.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 image")
    h, w = bgr.shape[:2]
    if h < 180 or abs(9 * w - 16 * h) > 0.02 * 16 * h:
        return False

    # Scale only the small regions, avoiding a full-frame resize.
    def region(x0, y0, x1, y1):
        return bgr[round(y0 * h / 540):round(y1 * h / 540),
                   round(x0 * w / 960):round(x1 * w / 960)]

    def contrast(patch):
        # White lettering/icons against a dark backing. Bright sky alone fails.
        green = patch[..., 1]
        return (np.count_nonzero(green > 140) > 0.04 * green.size
                and np.count_nonzero(green < 60) > 0.15 * green.size)

    # The boss can have a single red pip left. The nameplate is a fallback.
    b, g, r = region(53, 24, 97, 45).astype(np.int16).transpose(2, 0, 1)
    red = (r > 135) & (r > g + 50) & (r > b + 40)
    if np.count_nonzero(red) < 0.06 * red.size and not contrast(region(55, 58, 125, 73)):
        return False

    # The resurrection icons can be depleted, so also accept the item HUD.
    b, g, r = region(52, 459, 118, 479).astype(np.int16).transpose(2, 0, 1)
    pink = (r > 130) & (r > g + 25) & (b > g + 5)
    return bool(np.count_nonzero(pink) >= 0.08 * pink.size or contrast(region(875, 450, 902, 510)))
