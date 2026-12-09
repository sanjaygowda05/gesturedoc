"""Synthetic 3D hand with bendable finger joints, projected like MediaPipe landmarks.
Used by the tests only (no camera needed)."""
import numpy as np

# hand-local frame: palm faces the camera, fingers point up (-y), -z is towards the camera
MCP = {1: (0.32, -0.95), 2: (0.05, -1.0), 3: (-0.20, -0.92), 4: (-0.42, -0.80)}  # index..pinky
BONES = {1: (0.42, 0.25, 0.20), 2: (0.47, 0.28, 0.21), 3: (0.44, 0.27, 0.20), 4: (0.34, 0.20, 0.18)}
TOWARD_CAMERA = np.array([0.0, 0.0, -1.0])
CURLED = (75, 100, 60)       # knuckle, middle, top joint flexion in degrees
STRAIGHT = (5, 5, 5)

# thumb positions: extended out to the side, sticking straight out (thumbs up / down),
# or tucked across the curled fingers. Lengths match MediaPipe landmarks of real hands.
THUMB_BASE = np.array([0.20, -0.15, -0.05])
THUMB_BONES = (0.42, 0.34, 0.28)
THUMB_OUT = [(0.75, -0.65, -0.15)] * 3
THUMB_SIDE = [(0.95, -0.30, -0.10)] * 3
THUMB_TUCKED = [(0.3, -0.6, -0.7), (-0.4, -0.4, -0.8), (-0.85, -0.1, -0.5)]

SHAPES = {  # thumb, index, middle, ring, pinky (1 = extended)
    "open_palm": (1, 1, 1, 1, 1), "fist": (0, 0, 0, 0, 0), "point": (0, 1, 0, 0, 0),
    "peace": (0, 1, 1, 0, 0), "three": (0, 1, 1, 1, 0), "call_me": (1, 0, 0, 0, 1),
    "i_love_you": (1, 1, 0, 0, 1), "thumbs_up": (1, 0, 0, 0, 0), "thumbs_down": (1, 0, 0, 0, 0),
}


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _finger(base, lengths, flex, rng):
    d0 = _unit([base[0], base[1], 0.0])
    pts, p, theta = [], np.array([base[0], base[1], 0.0]), 0.0
    pts.append(p.copy())
    for length, f in zip(lengths, flex):
        theta += np.radians(f + rng.normal(0, 4))
        p = p + length * (np.cos(theta) * d0 + np.sin(theta) * TOWARD_CAMERA)
        pts.append(p.copy())
    return pts  # mcp, pip, dip, tip


def _thumb(dirs, rng, tip=None):
    p1 = THUMB_BASE
    pts, p = [p1], p1
    for length, d in zip(THUMB_BONES, dirs):
        p = p + length * _unit(np.asarray(d) + rng.normal(0, 0.05, 3))
        pts.append(p)
    if tip is not None:  # OK sign: thumb tip meets the index tip
        pts[3] = tip + rng.normal(0, 0.02, 3)
        pts[2] = (pts[1] + pts[3]) / 2 + np.array([0.08, 0, -0.05])
    return pts


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_hand(shape, rng, mirror=False, center=(0.5, 0.55), size=0.13):
    """21 landmarks [x, y, z] in MediaPipe-like units for the named shape."""
    pattern = SHAPES.get(shape, SHAPES["open_palm"])
    fingers = {i: _finger(MCP[i], BONES[i], STRAIGHT if pattern[i] else CURLED, rng)
               for i in range(1, 5)}
    if shape == "ok_sign":
        fingers[1] = _finger(MCP[1], BONES[1], (40, 70, 40), rng)
        for i in (2, 3, 4):
            fingers[i] = _finger(MCP[i], BONES[i], STRAIGHT, rng)
        thumb = _thumb(THUMB_OUT, rng, tip=fingers[1][3])
    elif shape in ("thumbs_up", "thumbs_down"):
        thumb = _thumb(THUMB_SIDE, rng)
    else:
        thumb = _thumb(THUMB_OUT if pattern[0] else THUMB_TUCKED, rng)
    # landmark order: wrist, thumb (1-4), index (5-8), middle (9-12), ring (13-16), pinky (17-20)
    pts = np.array([[0.0, 0.0, 0.0]] + list(thumb) + [q for i in range(1, 5) for q in fingers[i]])
    assert pts.shape == (21, 3)

    # random view: turn the hand a little out of the image plane and in the plane
    R = _rot("x", rng.uniform(-20, 20)) @ _rot("y", rng.uniform(-25, 25))
    pts = pts @ R.T
    if shape in ("thumbs_up", "thumbs_down"):
        # turn the hand so the thumb points up / down and the row of knuckles is vertical
        t = pts[4] - pts[2]
        want = -90 if shape == "thumbs_up" else 90   # image y grows downwards
        ang = want - np.degrees(np.arctan2(t[1], t[0])) + rng.uniform(-15, 15)
        pts = pts @ _rot("z", ang).T
    else:
        pts = pts @ _rot("z", rng.uniform(-20, 20)).T
    if mirror:
        pts[:, 0] *= -1
    pts = pts * size + rng.normal(0, 0.003, pts.shape)
    pts[:, 0] += center[0]
    pts[:, 1] += center[1]
    return pts.tolist()


def hand(shape, rng, side="Right", **kw):
    return {"side": side, "landmarks": make_hand(shape, rng, mirror=(side == "Left"), **kw)}
