"""Procedural mugs and bowls: closed, outward-oriented triangle meshes with UVs and normals, and glaze textures.

Used by src/slgc/mugbowl.py. The shapes and glazes passed a blind smell test (Dec 11, session 4: at the planner's
resolution a person tells mug from bowl by shape, and the objects look like real stoneware). Everything is drawn from
the random generator passed in, so an object is a pure function of its random stream.

Units: metres. Local frame: z up, base at z = 0, axis of revolution = z, a mug's handle on +x.
- Bowl: a foot ring and a wall curve from the foot to the rim (rim radius 4.5-7 cm, height 0.65-0.95 of the radius).
- Mug: a slightly tapered, possibly bellied cylinder (radius 3.6-4.8 cm, height 2.1-2.8 radii) and a C-shaped handle.
- Glaze: one of 16 muted glaze colours outside; inside the same or white/cream; sometimes a contrasting rim band, an
  unglazed (clay-coloured) foot, iron speckles; low-frequency mottling.
"""

import numpy as np
from PIL import Image


# ---- meshes ---------------------------------------------------------------------------
def _arc(c, rad, a0, a1, k):
    a = np.linspace(a0, a1, k)
    return np.stack([c[0] + rad * np.cos(a), c[1] + rad * np.sin(a)], 1)


def _profile_normals(p):
    """Outward normals (in the r-z plane) of a profile traversed from the bottom axis, up the outside, over the lip
    and down the inside back to the axis: rotate the tangent by -90 degrees."""
    t = np.gradient(p, axis=0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def revolve(profile, n=72):
    """Surface of revolution of an (r, z) profile whose first and last points lie on the axis (r = 0)."""
    p = np.asarray(profile, float)
    nr = _profile_normals(p)
    nr[0], nr[-1] = (0.0, -1.0), (0.0, 1.0)  # poles: bottom faces down, inner bottom faces up (into the cavity)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    v = 0.1 + 0.8 * s / s[-1]  # 10% margins: coarse mip levels at the poles must not wrap into the far end
    th = np.linspace(0, 2 * np.pi, n + 1)  # seam duplicated so the texture wraps
    c, si = np.cos(th), np.sin(th)
    V = np.concatenate([np.stack([r * c, r * si, np.full_like(c, z)], 1) for r, z in p])
    N = np.concatenate([np.stack([a * c, a * si, np.full_like(c, b)], 1) for a, b in nr])
    UV = np.concatenate([np.stack([th / (2 * np.pi), np.full_like(th, vi)], 1) for vi in v])
    F = []
    for i in range(len(p) - 1):
        for j in range(n):
            a, b, cc, d = i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j
            if p[i, 0] <= 1e-12:
                F.append((a, cc, d))
            elif p[i + 1, 0] <= 1e-12:
                F.append((a, b, cc))
            else:
                F += [(a, b, cc), (a, cc, d)]
    return V, UV, N, np.array(F)


def sweep_tube(path, a, b, k=24):
    """Closed tube along a path in the x-z plane; elliptical section with radius a in the plane and b along y."""
    P = np.asarray(path, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nn = np.stack([T[:, 2], np.zeros(len(T)), -T[:, 0]], 1)  # in-plane normal
    Y = np.array([0.0, 1.0, 0.0])
    ph = np.linspace(0, 2 * np.pi, k + 1)
    V, N, UV = [], [], []
    for i, (pt, nn) in enumerate(zip(P, Nn)):
        for j, f in enumerate(ph):
            V.append(pt + a * np.cos(f) * nn + b * np.sin(f) * Y)
            g = np.cos(f) * nn / a + np.sin(f) * Y / b  # normal of an ellipse
            N.append(g / np.linalg.norm(g))
            UV.append((j / k, i / (len(P) - 1)))
    F = []
    for i in range(len(P) - 1):
        for j in range(k):
            q0, q1 = i * (k + 1) + j, i * (k + 1) + j + 1
            F += [(q0, q1 + k + 1, q1), (q0, q0 + k + 1, q1 + k + 1)]
    for end, sgn in ((0, -1), (len(P) - 1, 1)):  # caps: fan around a centre vertex
        cidx = len(V)
        V.append(P[end]); N.append(sgn * T[end]); UV.append((0.5, end / (len(P) - 1)))  # noqa: E702
        ring = [end * (k + 1) + j for j in range(k)]
        for j in range(k):
            r0, r1 = ring[j], ring[(j + 1) % k]
            F.append((cidx, r1, r0) if sgn < 0 else (cidx, r0, r1))
    return np.array(V), np.array(UV), np.array(N), np.array(F)


def orient_outward(V, F):
    """Flip all faces if the signed volume is negative; return (F, volume)."""
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    return (F[:, ::-1], -vol) if vol < 0 else (F, vol)


def write_obj(path, V, UV, N, F):
    with open(path, "w") as f:
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V)
        f.writelines(f"vt {u:.6f} {w:.6f}\n" for u, w in UV)
        f.writelines(f"vn {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in N)
        f.writelines(f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n" for a, b, c in F)


def _smooth_polyline(P, step=0.001, sigma=0.003):
    """Resample a polyline at ~step and Gaussian-smooth it (sigma in metres), endpoints pinned; point reflection at
    the ends keeps straight ends straight. Rounds sharp corners into fillets of radius ~ sigma."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(int(s[-1] / step), 4) + 1)
    Q = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    k = int(3 * sigma / step)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * step / sigma) ** 2); w /= w.sum()  # noqa: E702
    pad = np.concatenate([2 * Q[0] - Q[k:0:-1], Q, 2 * Q[-1] - Q[-2:-k - 2:-1]])
    out = np.stack([np.convolve(pad[:, i], w, mode="valid") for i in (0, 1)], 1)
    out[0], out[-1] = Q[0], Q[-1]
    return out


def _with_lip_and_inside(outer, t, z_floor):
    """Outer profile (axis -> rim) + rounded lip + inner wall offset by t, down to a flat floor at z_floor."""
    R, H = outer[-1]
    lip = _arc((R - t / 2, H), t / 2, 0.0, np.pi, 9)[1:]
    no = _profile_normals(outer)
    inner = (outer - t * no)[::-1]
    inner = inner[inner[:, 1] > z_floor + 1e-4]
    inner = inner[inner[:, 0] > 1e-3]
    floor = np.array([[inner[-1, 0], z_floor], [inner[-1, 0] * 0.5, z_floor], [0.0, z_floor]])
    inside = _smooth_polyline(np.concatenate([inner, floor[1:]]))  # rounded wall-floor corner, as in real ware
    inside[-1, 0] = 0.0
    marks = dict(lip0=len(outer) - 1, lip1=len(outer) - 1 + len(lip))
    return np.concatenate([outer, lip, inside]), marks


def bowl_profile(R, H, foot_r, foot_h, t, p):
    """Bowl: flat base and foot ring of radius foot_r, wall curve r = foot_r + (R - foot_r) u, z = foot_h + (H -
    foot_h) u^(1/p) (p < 1: nearly flat near the foot, nearly vertical at the rim), rim radius R, height H."""
    f = 0.002
    base = np.array([[0.0, 0.0], [foot_r * 0.5, 0.0], [foot_r - f, 0.0]])
    fil = _arc((foot_r - f, f), f, -np.pi / 2, 0.0, 5)[1:]
    u = (1 - np.cos(np.linspace(0, np.pi, 40))) / 2
    wall = np.stack([foot_r + (R - foot_r) * u, foot_h + (H - foot_h) * u ** (1 / p)], 1)[1:]
    outer = np.concatenate([base, fil, [[foot_r, foot_h]], wall])
    prof, marks = _with_lip_and_inside(outer, t, foot_h + t)
    marks["foot"] = len(base) + len(fil)  # end of the (possibly unglazed) foot: the point (foot_r, foot_h)
    return prof, marks


def mug_profile(R, H, taper, belly, t, floor):
    """Mug body: bottom radius R * taper, top radius R, plus a belly bulge, height H; inner floor at z = floor."""
    c = 0.003
    Rb = R * taper
    base = np.array([[0.0, 0.0], [Rb * 0.5, 0.0], [Rb - c, 0.0]])
    fil = _arc((Rb - c, c), c, -np.pi / 2, 0.0, 6)[1:]
    z = np.linspace(c, H, 40)[1:]
    r = Rb + (R - Rb) * z / H + belly * R * np.sin(np.pi * z / H)
    outer = np.concatenate([base, fil, np.stack([r, z], 1)])
    prof, marks = _with_lip_and_inside(outer, t, floor)
    marks["foot"] = len(base) + len(fil) + 1  # a few mm up the wall
    return prof, (lambda zz: Rb + (R - Rb) * zz / H + belly * R * np.sin(np.pi * zz / H)), marks


def handle_path(rfun, H, t, z_top, z_bot, width, q, k=40):
    """C-shaped handle on +x from z_top down to z_bot, bulging `width` beyond the wall; ends buried in the wall."""
    u = np.linspace(0, np.pi, k)
    zm, hh = (z_top + z_bot) / 2, (z_top - z_bot) / 2
    z = zm + hh * np.cos(u)
    x = rfun(z) - t / 2 + (width + t / 2) * np.sin(u) ** q
    return np.stack([x, np.zeros_like(x), z], 1)


def make_bowl(rng):
    R = rng.uniform(0.045, 0.070)
    H = R * rng.uniform(0.65, 0.95)
    return dict(kind="bowl", R=R, H=H, foot_r=R * rng.uniform(0.42, 0.55), foot_h=rng.uniform(0.004, 0.008),
                t=rng.uniform(0.0035, 0.005), p=rng.uniform(0.5, 0.85))


def make_mug(rng):
    R = rng.uniform(0.036, 0.048)
    H = R * rng.uniform(2.1, 2.8)
    return dict(kind="mug", R=R, H=H, taper=rng.uniform(0.82, 1.0), belly=rng.uniform(0.0, 0.08),
                t=rng.uniform(0.003, 0.0045), floor=rng.uniform(0.006, 0.010),
                z_top=rng.uniform(0.72, 0.86), z_bot=rng.uniform(0.18, 0.35), width=rng.uniform(0.022, 0.034),
                q=rng.uniform(0.6, 1.0), ha=rng.uniform(0.0035, 0.0045), hb=rng.uniform(0.006, 0.008))


def build(params, out_prefix):
    """Write the object's OBJ file(s); returns the list of (file, volume). Adds params['bands'] and
    params['v_per_m'] (texture coordinates of the foot end, lip start and lip end, for the glaze)."""
    files = []
    if params["kind"] == "bowl":
        prof, marks = bowl_profile(params["R"], params["H"], params["foot_r"], params["foot_h"], params["t"],
                                   params["p"])
        parts = [("body", revolve(prof))]
    else:
        prof, rfun, marks = mug_profile(params["R"], params["H"], params["taper"], params["belly"], params["t"],
                                        params["floor"])
        H = params["H"]
        path = handle_path(rfun, H, params["t"], params["z_top"] * H, params["z_bot"] * H, params["width"],
                           params["q"])
        parts = [("body", revolve(prof)), ("handle", sweep_tube(path, params["ha"], params["hb"]))]
    for name, (V, UV, N, F) in parts:
        F, vol = orient_outward(V, F)
        f = f"{out_prefix}_{name}.obj"
        write_obj(f, V, UV, N, F)
        files.append((f, vol))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    params["bands"] = {k: float(s[i] / s[-1]) for k, i in marks.items()}  # v of foot end, lip start, lip end
    params["v_per_m"] = float(1 / s[-1])
    return files


# ---- glaze textures -----------------------------------------------------------------------
# muted glaze colours (linear-ish RGB in [0, 1]); "speckle" glazes get dense iron spots
GLAZES = {"white": (0.94, 0.94, 0.92), "cream": (0.93, 0.89, 0.80), "oatmeal": (0.84, 0.79, 0.70),
          "light grey": (0.76, 0.76, 0.75), "charcoal": (0.22, 0.22, 0.23), "black": (0.10, 0.10, 0.11),
          "navy": (0.17, 0.22, 0.36), "slate blue": (0.38, 0.47, 0.58), "celadon": (0.66, 0.75, 0.66),
          "sage": (0.52, 0.60, 0.50), "brick red": (0.58, 0.20, 0.16), "terracotta": (0.70, 0.44, 0.33),
          "mustard": (0.78, 0.62, 0.30), "dusty pink": (0.85, 0.66, 0.66), "tenmoku": (0.33, 0.20, 0.13),
          "teal": (0.22, 0.45, 0.47)}
SPECKLED = {"oatmeal", "cream", "light grey"}
CLAYS = [(0.80, 0.70, 0.58), (0.62, 0.45, 0.35), (0.72, 0.66, 0.60)]


def _noise(rng, shape, cells):
    low = rng.normal(size=cells)
    img = Image.fromarray(((low - low.min()) / np.ptp(low) * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, dtype=float) / 255 - 0.5


def glaze_textures(prefix, kind, bands, rng, W=256, H=1024):
    """Write {prefix}_body.png (banded along v: foot | outer wall | rim | inside) and {prefix}_handle.png (plain);
    returns a short description. Image row 0 is v = 1 (OpenGL convention: v = 0 is the bottom row)."""
    outer_name = list(GLAZES)[rng.integers(len(GLAZES))]
    outer = np.array(GLAZES[outer_name])
    inner = outer if rng.random() < 0.55 else np.array(GLAZES[["white", "cream"][rng.integers(2)]])
    v = np.clip((1 - (np.arange(H) + 0.5) / H - 0.1) / 0.8, 0, 1)  # profile fraction; revolve maps it to [0.1, 0.9]
    col = np.repeat(outer[None], H, 0)
    col[v >= bands["lip1"]] = inner
    desc = [outer_name] + ([] if inner is outer else ["white inside"])
    if rng.random() < 0.25:  # contrasting rim band: the lip and a few mm of the outer wall below it
        rim = np.array(GLAZES[["tenmoku", "charcoal", "white", "navy"][rng.integers(4)]])
        if np.abs(rim - outer).sum() > 0.3:
            w = rng.uniform(0.003, 0.010) * bands["v_per_m"]
            col[(v >= bands["lip0"] - w) & (v <= bands["lip1"])] = rim
            desc.append("rim band")
    if rng.random() < (0.5 if kind == "bowl" else 0.3):  # unglazed foot
        col[v <= bands["foot"]] = CLAYS[rng.integers(len(CLAYS))]
        desc.append("unglazed foot")
    img = col[:, None, :] * (1 + 0.06 * _noise(rng, (H, W), (64, 16))[..., None]) \
        * (1 + 0.015 * rng.normal(size=(H, W, 1)))
    dens = 0.02 if outer_name in SPECKLED else 0.0015
    img[rng.random((H, W)) < dens] *= 0.6
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{prefix}_body.png")
    himg = outer[None, None] * (1 + 0.06 * _noise(rng, (128, 128), (8, 8))[..., None]) * np.ones((128, 128, 1))
    himg[rng.random((128, 128)) < dens] *= 0.6
    Image.fromarray((np.clip(himg, 0, 1) * 255).astype(np.uint8)).save(f"{prefix}_handle.png")
    return ", ".join(desc)


def make_object(rng, label, prefix):
    """Generate one mug (label 0) or bowl (label 1): writes its meshes ({prefix}_body.obj [, _handle.obj]) and
    textures; returns its spec (kind, description, shape parameters, mesh and texture files, shininess)."""
    kind = "mug" if label == 0 else "bowl"
    p = (make_mug if label == 0 else make_bowl)(rng)
    files = build(p, prefix)
    assert all(v > 0 for _, v in files), files
    p["bands"]["v_per_m"] = p["v_per_m"]
    desc = glaze_textures(prefix, kind, p["bands"], rng)
    shin = float(rng.uniform(0.3, 0.7))
    parts = [f[:-4].rsplit("_", 1)[-1] for f, _ in files]
    return dict(kind=kind, desc=desc, params={k: v for k, v in p.items() if k not in ("bands", "v_per_m")},
                meshes=[(part, f) for part, (f, _) in zip(parts, files)],
                tex={part: f"{prefix}_{part}.png" for part in ("body", "handle")}, shin=shin)
