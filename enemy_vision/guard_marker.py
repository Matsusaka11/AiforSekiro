"""Extra pixel-only probe of the white lock-on reticle. Not an in-game position."""
import cv2
import numpy as np


def marker(bgr, *, center_x=.5, center_y=None, wide=False):
    """Small, near-white, locally contrasting disk in the middle of the image."""
    h, w = bgr.shape[:2]
    scale = h / 540.
    offset = round((center_x-.5)*w)
    x0 = max(0, int(.405*w)+offset)
    x1 = min(w, int(.595*w)+offset)
    top, bottom = (.09, .68) if center_y is None else (max(.07, center_y-.16), min(.8, center_y+.16))
    if wide:
        # Veto a lock toggle when the camera pushed the dot out of its usual crop.
        # This wider, less selective search never feeds the weapon tracker.
        x0, x1, top, bottom = int(.02*w), int(.98*w), .075, .85
    y0 = int(top*h)
    roi = bgr[y0:int(bottom*h), x0:x1]
    if roi.size == 0:
        return (0., 0., 0.)
    ch = cv2.split(roi)
    white = cv2.min(ch[0], cv2.min(ch[1],ch[2]))
    _,_,stat,xy = cv2.connectedComponentsWithStats(cv2.threshold(white,190,255,cv2.THRESH_BINARY)[1])
    width, height, area = stat.T[2:]
    use = ((area >= 4*scale**2) & (area <= 27*scale**2)
           & (width >= 2*scale) & (height >= 2*scale) & (width <= 7*scale)
           & (height <= 7*scale) & (np.abs(width-height) <= 2*scale))
    reach = round(7*scale)
    r = max(1, round(scale))
    best = (0.,0.,0.)
    for i in np.flatnonzero(use):
        x,y = int(round(xy[i,0])), int(round(xy[i,1]))
        if min(x,y,white.shape[0]-y,white.shape[1]-x) < reach:
            continue
        center = cv2.mean(white[y-r:y+r+1,x-r:x+r+1])[0]
        ring = cv2.mean(white[y-reach:y+reach+1,x-reach:x+reach+1])[0]
        contrast = center-ring
        px = (x+x0)/w
        merit = contrast - (0 if wide else 520*abs(px-center_x)) - 3*abs(area[i]/(scale*scale)-12)
        if center>184 and merit>max(42,best[0]):
            best = (merit, px, (y+y0)/h)
    return best
