"""Planner datasets: first frames of LIBERO-Spatial scenes, rendered from controlled camera viewpoints.

A planner sees one image, the first frame o_0 of an episode, and predicts which of two tasks (A, B) the scene
belongs to. The spurious cue is the camera azimuth. Task A's demos are rendered from the range
R_A = [c_A - r, c_A + r] and task B's from R_B, except for m counterexample ("minority") demos per task, which are
rendered from the other task's range. rho = 1 - m/n is the fraction of demos whose viewpoint agrees with their task.
All of a demo's views come from one range, so minority demos are distinct scenes.

Splits per task, fixed for the whole project:
- LIBERO's 50 demos -> 40 pool demos (training) + 10 validation demos, by a fixed permutation (SPLIT_SEED).
- Test scenes: LIBERO's 50 fixed start states. They are new scenes, not the demos' starting states (nearest demo
  1-2.6 cm away in summed object positions, about the spacing between demos). Each is placed with a fresh cabinet/stove
  layout and settled as in LIBERO's evaluation (LiberoScene.start_from_init_state).

build_dataset() writes one directory per (task pair, range centres, radius):
- pool_seed{s}.npz: every pool demo rendered from BOTH ranges, V views each, plus seed s's demo order. A training
  set (n, m) is a selection from it (training_indices): the first n demos in seed s's order, of which the first m use
  the other task's range. Sets are nested: raising m only turns majority demos into minority ones; raising n only
  adds majority demos.
- val.npz: the 10 validation demos per task, from both ranges.
- test.npz: the 50 settled start states per task, from both ranges, plus their states and fixture layouts (so a
  closed-loop evaluation can start from the same scenes).
- manifest.json: configuration, demo splits, renderer, image hashes.

Every image file holds images (N, H, W, 3) uint8 (upright), label (N,) 0 = task A / 1 = task B, view (N,)
0 = A's range / 1 = B's range, azimuth (N,) degrees, and item (N,): the demo's position in the pool or validation
list, or the start-state index. A row with label != view is a conflict (minority-type) image.

Bowl spread (optional, s > 0): every scene's target bowl is moved from where LIBERO put it by an offset drawn
uniformly from a disc of radius s in the table plane, the same for all of the scene's views and both ranges, and for
every training seed (a scene is a scene). Nothing else moves. The offset is s times a unit-disc draw keyed by (scene
kind, task, item), so datasets with different s show the same scenes, scaled. A draw that would make the bowl touch
anything but its support is redrawn (LiberoScene.shift_target); redraws are counted in the manifest. With s = 0 the
dataset is exactly the unspread one (same files, same directory name). Image files of spread datasets also hold
bowl_offset (2, items, 2) in metres, per task and item, and test.npz's scene states include the move.

Viewpoints within a range are stratified: k views of one scene fall one in each of k equal slices of the range, at a
uniform position within the slice. Each view is still uniform over the range, and a scene's views are spread out.
Random streams are keyed by (purpose, seed, task, range), so files built in different calls, or with a different
list of seeds, are identical.

Table-colour shortcut (build_table_dataset; Dec 10). The spurious cue is the table's colour instead of the viewpoint:
"view" then means the colour (0 = A's colour, orange by default; 1 = B's colour, blue), and everything downstream
(training_indices, selection, metrics) is unchanged. The camera azimuth becomes a nuisance shared by both tasks:
uniform over [45 - w/2, 45 + w/2]. A training example is a unit, not a demo: each pool demo gives `draws` units, each
with its own azimuth (stratified over the demo's units: unit k of a demo falls in slice k of the range), shade offset
and bowl offset, so n and m count units (n up to 40 * draws). Every unit is rendered in both colours, at the same
azimuth and bowl position (a matched pair). Shade: offset j uniform in [-shade, shade] per input channel, minus its
mean (so the channel mean is fixed); A's version is colours[0] + j and B's is colours[1] - j, so the pair is
symmetric about the midpoint of the two colours (grey for the default colours, which sum to 1.307 per channel):
equal channel mean and saturation, hence the bowl is equally visible in both versions (colour check, Dec 10).
Pool units are drawn per training seed (a seed is a fresh dataset draw plus a counterexample order); validation units
use VAL_SEED and test units TEST_SEED unless another test seed is given (a fresh test set). Test units: `test_draws`
per LIBERO start state, all from the state's one settled scene and fixture layout. Each unit's draws come from its own
random stream, keyed by (purpose, kind, seed, task, unit). Image files also hold table_rgb (N, 3), the input colour.
"""

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from .libero_scene import REPO_ROOT, LiberoScene, dataset_filename, load_init_states, task_name

N_DEMOS, POOL_SIZE = 50, 40
SPLIT_SEED = 0
VAL_SEED, TEST_SEED = 10_000, 20_000  # fixed: validation and test viewpoints are shared by all runs
# Purposes, the first word of every random stream's key. They must differ: numpy pads short keys with zeros, so
# [0, t] and [0, t, 0, 0] would be the same stream.
_POOL, _VAL, _TEST, _ORDER, _SPLIT = 0, 1, 2, 3, 4
_SPREAD = 6  # 5 is planner_common's practitioner splits
_UNIT, _UNIT_ORDER = 7, 8  # table-colour datasets: per-unit draws, unit order
MAX_REDRAWS = 1000
IMAGE_FIELDS = ("images", "label", "view", "azimuth", "item")
EXTRA_FIELDS = ("table_rgb",)  # per-image fields kept when present (table-colour datasets)

# Table-colour shortcut (colour check, Dec 10: chosen by appearance before any run; the same rendered channel mean as
# LIBERO's wood table, 0.62, and equal luminance, channel mean and bowl contrast for the two colours).
TABLE_COLOURS = ((0.860, 0.608, 0.492), (0.447, 0.699, 0.815))  # input RGB: orange (A's colour), blue (B's colour)
TABLE_SHADE = 0.08  # half-width of the per-unit shade offset, per input channel
TABLE_AZ_CENTRE = 45.0  # centre of the shared azimuth range (deg)
TABLE_DRAWS = 5  # default units per pool demo (n up to 200)


def demo_split(task):
    """Fixed split of a task's 50 demos: (pool keys [40], validation keys [10]), each in a fixed order."""
    keys = np.array([f"demo_{i}" for i in range(N_DEMOS)])
    perm = np.random.default_rng([_SPLIT, SPLIT_SEED, int(task)]).permutation(N_DEMOS)
    return list(keys[perm[:POOL_SIZE]]), list(keys[perm[POOL_SIZE:]])


def demo_order(seed, task):
    """Seed's order of the 40 pool demos (positions in the pool list); a training set takes the first n."""
    return np.random.default_rng([_ORDER, seed, int(task)]).permutation(POOL_SIZE)


def sample_azimuths(rng, centre, radius, k):
    """k stratified azimuths in [centre - radius, centre + radius]: one uniform draw in each of k equal slices."""
    edges = centre - radius + 2 * radius * np.arange(k) / k
    return edges + rng.uniform(0, 2 * radius / k, size=k)


def test_layout_seed(task, i):
    """Seed of the cabinet/stove layout for test scene i of a task."""
    return 1000 * int(task) + int(i)


def dataset_dirname(pair, centres, radius, spread_cm=0.0):
    a, b = pair
    name = f"pair{a}-{b}_c{centres[0]:g}-{centres[1]:g}_r{radius:g}"
    return name + (f"_s{spread_cm:g}" if spread_cm else "")


def unit_disc(rng):
    """One point uniform in the unit disc."""
    u = rng.random(2)
    return np.sqrt(u[0]) * np.array([np.cos(2 * np.pi * u[1]), np.sin(2 * np.pi * u[1])])


def place_bowl(scene, state, spread_cm, kind, task, item):
    """Move the scene's target bowl by its spread offset. Returns (state, offset in m, number of redraws).

    kind: 0 = pool demo, 1 = validation demo, 2 = test scene; item = its index in that list.
    """
    if not spread_cm:
        return state, np.zeros(2), 0
    rng = np.random.default_rng([_SPREAD, int(kind), int(task), int(item)])
    return _shift_bowl(scene, state, spread_cm, rng, f"task {task}, kind {kind}, item {item}")


def _shift_bowl(scene, state, spread_cm, rng, what):
    """Move the target bowl by spread_cm times a unit-disc draw from rng, redrawing positions that touch anything but
    its support. Returns (state, offset in m, number of redraws)."""
    for k in range(MAX_REDRAWS):
        offset = spread_cm / 100 * unit_disc(rng)
        moved = scene.shift_target(state, offset)
        if moved is not None:
            return moved, offset, k
    raise RuntimeError(f"no free bowl position within {spread_cm} cm ({what})")


# ---- table-colour shortcut ------------------------------------------------------------
def table_dirname(pair, width, spread_cm=0.0, test_seed=TEST_SEED, draws=TABLE_DRAWS):
    a, b = pair
    name = f"pair{a}-{b}_table_w{width:g}" + (f"_s{spread_cm:g}" if spread_cm else "")
    name += f"_d{draws}" if int(draws) != TABLE_DRAWS else ""
    return name + (f"_test{test_seed}" if int(test_seed) != TEST_SEED else "")


def table_azimuths(width):
    return [TABLE_AZ_CENTRE - width / 2, TABLE_AZ_CENTRE + width / 2]


def unit_order(seed, task, n_units):
    """Seed's order of a task's pool units (table-colour datasets); a training set takes the first n."""
    return np.random.default_rng([_UNIT_ORDER, seed, int(task)]).permutation(n_units)


def shade_offset(rng, half_width):
    """Shade offset: uniform in [-half_width, half_width] per channel, minus its mean (channel mean unchanged)."""
    j = rng.uniform(-half_width, half_width, size=3)
    return j - j.mean()


def table_rgb(view, j, colours=TABLE_COLOURS):
    """Input table colour for shortcut value `view` (0 = A's colour) and shade offset j: A's colour + j, B's - j."""
    return np.asarray(colours[view], dtype=float) + (j if view == 0 else -j)


def unit_draws(kind, seed, task, unit, draws, azimuths, shade):
    """A unit's random stream and its azimuth and shade offset. kind: 0 pool, 1 validation, 2 test.

    The azimuth is stratified over a demo's (or start state's) `draws` units: unit u falls in slice u % draws. The
    stream is returned so the bowl offset can be drawn from it next.
    """
    rng = np.random.default_rng([_UNIT, int(kind), int(seed), int(task), int(unit)])
    lo, hi = azimuths
    az = lo + ((unit % draws) + rng.uniform()) * (hi - lo) / draws
    return rng, float(az), shade_offset(rng, shade)


def gl_info():
    """Vendor and renderer of the current OpenGL context (call after a render)."""
    try:
        from OpenGL import GL

        return {k: GL.glGetString(getattr(GL, f"GL_{k.upper()}")).decode() for k in ("vendor", "renderer", "version")}
    except Exception as e:  # the record is informative only; never fail a build over it
        return {"vendor": "unknown", "renderer": f"unknown ({e})", "version": "unknown"}


class _Rows:
    """Accumulates rendered images and their labels for one file."""

    def __init__(self):
        self.images, self.label, self.view, self.azimuth, self.item = [], [], [], [], []
        self.rgb = []  # table colour per image (table-colour datasets only)

    def add_image(self, image, label, view, azimuth, item, rgb):
        self.images.append(image)
        self.label.append(label)
        self.view.append(view)
        self.azimuth.append(azimuth)
        self.item.append(item)
        self.rgb.append(rgb)

    def add(self, scene, state, azimuths, label, view, item):
        for az in azimuths:
            scene.set_camera_azimuth(az)
            self.images.append(scene.render_state(state))
            self.label.append(label)
            self.view.append(view)
            self.azimuth.append(az)
            self.item.append(item)

    def arrays(self):
        d = {
            "images": np.stack(self.images).astype(np.uint8),
            "label": np.asarray(self.label, dtype=np.int64),
            "view": np.asarray(self.view, dtype=np.int64),
            "azimuth": np.asarray(self.azimuth, dtype=np.float32),
            "item": np.asarray(self.item, dtype=np.int64),
        }
        if self.rgb:
            d["table_rgb"] = np.asarray(self.rgb, dtype=np.float32)
        return d


def render_task(job):
    """Render everything one task contributes to a dataset. Runs in a worker process (own simulator).

    Each random stream (purpose, seed, task, range) is consumed scene by scene in list order, k draws per scene.
    """
    import h5py

    task, label, cfg = job["task"], job["label"], job["cfg"]
    centres, radius, spread = cfg["centres"], cfg["radius"], cfg.get("spread_cm", 0.0)
    scene = LiberoScene(task, size=cfg["size"])
    pool_keys, val_keys = demo_split(task)
    out = {"pool": {}, "pool_keys": pool_keys, "val_keys": val_keys, "offsets": {}, "redraws": {}}

    def place(state, kind, item):
        state, offset, redraws = place_bowl(scene, state, spread, kind, task, item)
        out["offsets"].setdefault(kind, []).append(offset)
        out["redraws"][kind] = out["redraws"].get(kind, 0) + redraws
        return state

    # Demo first frames: o_0 is rendered from states[0], the state before the first action (libero_scene note 2).
    # Only states[0] and the scene XML of each demo are read, so the file is read in place rather than staged.
    with h5py.File(Path(cfg["libero_data"]) / dataset_filename(task), "r") as f:
        def load_first_frame(key):
            g = f[f"data/{key}"]
            scene.load_layout(g.attrs["model_file"])
            return g["states"][0]

        rows = {s: _Rows() for s in job["seeds"]}
        rngs = {s: [np.random.default_rng([_POOL, s, int(task), v]) for v in (0, 1)] for s in job["seeds"]}
        for i, key in enumerate(pool_keys):
            state = place(load_first_frame(key), 0, i)
            for s in job["seeds"]:
                for v in (0, 1):
                    rows[s].add(scene, state, sample_azimuths(rngs[s][v], centres[v], radius, cfg["views"]),
                                label, v, i)
        out["pool"] = {s: r.arrays() for s, r in rows.items()}

        if job["val"]:
            rows = _Rows()
            rngs = [np.random.default_rng([_VAL, VAL_SEED, int(task), v]) for v in (0, 1)]
            for i, key in enumerate(val_keys):
                state = place(load_first_frame(key), 1, i)
                for v in (0, 1):
                    rows.add(scene, state, sample_azimuths(rngs[v], centres[v], radius, cfg["val_views"]), label, v, i)
            out["val"] = rows.arrays()

    if job["test"]:
        rows, states, layouts = _Rows(), [], []
        rngs = [np.random.default_rng([_TEST, TEST_SEED, int(task), v]) for v in (0, 1)]
        for i, s0 in enumerate(load_init_states(task)[: cfg["test_scenes"]]):
            state, layout = scene.start_from_init_state(s0, layout_seed=test_layout_seed(task, i))
            state = place(state, 2, i)
            states.append(state)
            layouts.append(layout)
            for v in (0, 1):
                rows.add(scene, state, sample_azimuths(rngs[v], centres[v], radius, cfg["test_views"]), label, v, i)
        d = rows.arrays()
        bodies = sorted(layouts[0])
        d["scene_state"] = np.stack(states)
        d["fixture_bodies"] = np.array(bodies)
        d["fixture_pos"] = np.stack([[lay[b][0] for b in bodies] for lay in layouts])
        d["fixture_quat"] = np.stack([[lay[b][1] for b in bodies] for lay in layouts])
        out["test"] = d

    out["gl"] = gl_info()
    scene.close()
    return out


def render_task_table(job):
    """Render everything one task contributes to a table-colour dataset (module docstring). Runs in a worker process.

    Offsets and redraws are recorded per file: ("pool", seed), "val", "test".
    """
    import h5py

    task, label, cfg = job["task"], job["label"], job["cfg"]
    spread, azimuths, shade, colours = cfg.get("spread_cm", 0.0), cfg["azimuths"], cfg["shade"], cfg["colours"]
    scene = LiberoScene(task, size=cfg["size"])
    pool_keys, val_keys = demo_split(task)
    out = {"pool": {}, "pool_keys": pool_keys, "val_keys": val_keys, "offsets": {}, "redraws": {}}

    def unit(rows, state, kind, seed, u, draws, file_key):
        """Draw unit u, render it in both colours into rows; returns its (possibly moved) state."""
        rng, az, j = unit_draws(kind, seed, task, u, draws, azimuths, shade)
        offset, redraws = np.zeros(2), 0
        if spread:
            state, offset, redraws = _shift_bowl(scene, state, spread, rng, f"task {task}, kind {kind}, seed {seed}, unit {u}")
        out["offsets"].setdefault(file_key, []).append(offset)
        out["redraws"][file_key] = out["redraws"].get(file_key, 0) + redraws
        scene.set_camera_azimuth(az)
        for v in (0, 1):
            rgb = table_rgb(v, j, colours)
            scene.set_table_color([*rgb, 1.0])
            rows.add_image(scene.render_state(state), label, v, az, u, rgb)
        return state

    with h5py.File(Path(cfg["libero_data"]) / dataset_filename(task), "r") as f:
        def load_first_frame(key):
            g = f[f"data/{key}"]
            scene.load_layout(g.attrs["model_file"])
            return g["states"][0]

        rows = {s: _Rows() for s in job["seeds"]}
        for i, key in enumerate(pool_keys):
            state = load_first_frame(key)
            for s in job["seeds"]:
                for k in range(cfg["draws"]):
                    unit(rows[s], state, 0, s, i * cfg["draws"] + k, cfg["draws"], ("pool", s))
        out["pool"] = {s: r.arrays() for s, r in rows.items()}

        if job["val"]:
            rows = _Rows()
            for i, key in enumerate(val_keys):
                state = load_first_frame(key)
                for k in range(cfg["val_draws"]):
                    unit(rows, state, 1, cfg["val_seed"], i * cfg["val_draws"] + k, cfg["val_draws"], "val")
            out["val"] = rows.arrays()

    if job["test"]:
        rows, states, layouts = _Rows(), [], []
        for i, s0 in enumerate(load_init_states(task)[: cfg["test_scenes"]]):
            state0, layout = scene.start_from_init_state(s0, layout_seed=test_layout_seed(task, i))
            for k in range(cfg["test_draws"]):
                states.append(unit(rows, state0, 2, cfg["test_seed"], i * cfg["test_draws"] + k, cfg["test_draws"],
                                   "test"))
                layouts.append(layout)
        d = rows.arrays()
        bodies = sorted(layouts[0])
        d["scene_state"] = np.stack(states)  # per test unit (the bowl offset differs between a state's units)
        d["fixture_bodies"] = np.array(bodies)
        d["fixture_pos"] = np.stack([[lay[b][0] for b in bodies] for lay in layouts])
        d["fixture_quat"] = np.stack([[lay[b][1] for b in bodies] for lay in layouts])
        out["test"] = d

    out["gl"] = gl_info()
    scene.close()
    return out


def _concat(parts):
    keys = IMAGE_FIELDS + tuple(k for k in EXTRA_FIELDS if all(k in p for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _sha256(images):
    return hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest()


def build_dataset(out_dir, pair, centres, radius, seeds, *, spread_cm=0.0, size=128, views=4, val_views=8,
                  test_views=8, test_scenes=50, libero_data=None, workers=1, overwrite=False, log=print):
    """Render a planner dataset into out_dir (see the module docstring). Files that exist are kept unless overwrite.

    pair = (task A, task B) as task numbers; centres = (c_A, c_B) in degrees; label 0 is task A, view 0 is A's range;
    spread_cm = radius s of the bowl spread in cm (0 = LIBERO's positions).
    One simulator per task; with workers >= 2 the two tasks render in parallel processes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair = [int(t) for t in pair]
    centres = [float(c) for c in centres]
    if abs(centres[1] - centres[0]) < 2 * radius:
        raise ValueError(f"ranges overlap: centres {centres}, radius {radius}")
    cfg = {
        "pair": pair, "tasks": [task_name(t) for t in pair], "centres": centres, "radius": float(radius),
        "size": int(size), "views": int(views), "val_views": int(val_views), "test_views": int(test_views),
        "test_scenes": int(test_scenes), "split_seed": SPLIT_SEED, "val_seed": VAL_SEED, "test_seed": TEST_SEED,
    }
    if spread_cm:  # only when used, so unspread datasets keep their configuration
        cfg["spread_cm"] = float(spread_cm)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"config": cfg, "files": {}}
    if manifest["config"] != cfg:
        raise ValueError(f"{out_dir} holds a dataset with a different configuration:\n"
                         f"  existing {manifest['config']}\n  requested {cfg}")

    todo_seeds = [int(s) for s in seeds if overwrite or not (out_dir / f"pool_seed{s}.npz").exists()]
    do_val = overwrite or not (out_dir / "val.npz").exists()
    do_test = overwrite or not (out_dir / "test.npz").exists()
    if not (todo_seeds or do_val or do_test):
        log(f"{out_dir}: all requested files exist")
        return manifest
    log(f"{out_dir}: rendering pool seeds {todo_seeds}, val {do_val}, test {do_test}")

    libero_data = Path(libero_data) if libero_data else REPO_ROOT / "data" / "libero"
    jobs = [{"task": t, "label": label, "seeds": todo_seeds, "val": do_val, "test": do_test,
             "cfg": {**cfg, "libero_data": str(libero_data)}} for label, t in enumerate(pair)]
    if workers > 1:
        with mp.get_context("spawn").Pool(2) as p:
            res = p.map(render_task, jobs)
    else:
        res = [render_task(j) for j in jobs]

    # Never mix renderers (GPU vs. software OpenGL differ by ~1/255 per pixel): one vendor per dataset.
    vendors = {r["gl"]["vendor"] for r in res} | {f["renderer"]["vendor"] for f in manifest["files"].values()}
    if len(vendors) > 1:
        raise RuntimeError(f"renderer vendors differ ({vendors}); build each dataset with one renderer")

    def save(name, d):
        np.savez_compressed(out_dir / name, **d)
        manifest["files"][name] = {"rows": int(len(d["label"])), "sha256": _sha256(d["images"]),
                                   "renderer": res[0]["gl"], "mujoco_gl": os.environ.get("MUJOCO_GL", "")}
        log(f"  wrote {name}: {len(d['label'])} images")

    def offsets(d, kind):
        if spread_cm:
            d["bowl_offset"] = np.stack([np.stack(r["offsets"][kind]) for r in res])
        return d

    for s in todo_seeds:
        d = offsets(_concat([r["pool"][s] for r in res]), 0)
        d["order"] = np.stack([demo_order(s, t) for t in pair])
        save(f"pool_seed{s}.npz", d)
    if do_val:
        save("val.npz", offsets(_concat([r["val"] for r in res]), 1))
    if do_test:
        d = offsets(_concat([r["test"] for r in res]), 2)
        if not np.array_equal(res[0]["test"]["fixture_bodies"], res[1]["test"]["fixture_bodies"]):
            raise RuntimeError("the two tasks have different fixtures")
        d["fixture_bodies"] = res[0]["test"]["fixture_bodies"]
        for k in ("scene_state", "fixture_pos", "fixture_quat"):  # per task: (2, scenes, ...); states differ in size
            for label, r in enumerate(res):
                d[f"{k}_{label}"] = r["test"][k]
        save("test.npz", d)

    manifest["splits"] = {str(t): {"pool": r["pool_keys"], "val": r["val_keys"]} for t, r in zip(pair, res)}
    if spread_cm:
        names = {0: "pool", 1: "val", 2: "test"}
        redraws = manifest.setdefault("bowl_redraws", {})
        for t, r in zip(pair, res):
            redraws.setdefault(str(t), {}).update({names[k]: v for k, v in r["redraws"].items()})
        log("  bowl redraws (positions that would touch another object): "
            + "; ".join(f"task {t}: {v}" for t, v in redraws.items()))
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def build_table_dataset(out_dir, pair, width, seeds, *, spread_cm=0.0, size=128, draws=TABLE_DRAWS, val_draws=8, test_draws=8,
                        test_scenes=50, test_seed=TEST_SEED, colours=TABLE_COLOURS, shade=TABLE_SHADE,
                        libero_data=None, workers=1, overwrite=False, log=print):
    """Render a table-colour dataset into out_dir (module docstring). Files that exist are kept unless overwrite.

    pair = (task A, task B); label 0 is task A, view 0 is A's colour (colours[0]); width = w, the width (deg) of the
    azimuth range shared by both tasks, centred at TABLE_AZ_CENTRE; spread_cm = bowl spread radius s (cm); draws =
    units per pool demo (n up to 40 * draws); test_seed: TEST_SEED, or another for a fresh test set.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair = [int(t) for t in pair]
    colours = [[float(c) for c in rgb] for rgb in colours]
    lo_hi = [float(np.min(np.subtract(c, shade * 4 / 3))) for c in colours] + \
            [float(np.max(np.add(c, shade * 4 / 3))) for c in colours]
    if min(lo_hi) < 0 or max(lo_hi) > 1:  # mean-removed offsets reach 4/3 of the half-width in one channel
        raise ValueError(f"colours {colours} with shade {shade} can leave [0, 1]")
    cfg = {
        "pair": pair, "tasks": [task_name(t) for t in pair], "shortcut": "table", "azimuths": table_azimuths(width),
        "colours": colours, "shade": float(shade), "size": int(size), "draws": int(draws), "val_draws": int(val_draws),
        "test_draws": int(test_draws), "test_scenes": int(test_scenes), "split_seed": SPLIT_SEED,
        "val_seed": VAL_SEED, "test_seed": int(test_seed),
    }
    if spread_cm:
        cfg["spread_cm"] = float(spread_cm)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"config": cfg, "files": {}}
    if manifest["config"] != cfg:
        raise ValueError(f"{out_dir} holds a dataset with a different configuration:\n"
                         f"  existing {manifest['config']}\n  requested {cfg}")

    todo_seeds = [int(s) for s in seeds if overwrite or not (out_dir / f"pool_seed{s}.npz").exists()]
    do_val = overwrite or not (out_dir / "val.npz").exists()
    do_test = overwrite or not (out_dir / "test.npz").exists()
    if not (todo_seeds or do_val or do_test):
        log(f"{out_dir}: all requested files exist")
        return manifest
    log(f"{out_dir}: rendering pool seeds {todo_seeds}, val {do_val}, test {do_test}")

    libero_data = Path(libero_data) if libero_data else REPO_ROOT / "data" / "libero"
    jobs = [{"task": t, "label": label, "seeds": todo_seeds, "val": do_val, "test": do_test,
             "cfg": {**cfg, "libero_data": str(libero_data)}} for label, t in enumerate(pair)]
    if workers > 1:
        with mp.get_context("spawn").Pool(2) as p:
            res = p.map(render_task_table, jobs)
    else:
        res = [render_task_table(j) for j in jobs]

    vendors = {r["gl"]["vendor"] for r in res} | {f["renderer"]["vendor"] for f in manifest["files"].values()}
    if len(vendors) > 1:
        raise RuntimeError(f"renderer vendors differ ({vendors}); build each dataset with one renderer")

    def save(name, d, file_key):
        if spread_cm:
            d["bowl_offset"] = np.stack([np.stack(r["offsets"][file_key]) for r in res])  # (2 tasks, units, 2)
        np.savez_compressed(out_dir / name, **d)
        manifest["files"][name] = {"rows": int(len(d["label"])), "sha256": _sha256(d["images"]),
                                   "renderer": res[0]["gl"], "mujoco_gl": os.environ.get("MUJOCO_GL", "")}
        log(f"  wrote {name}: {len(d['label'])} images")

    n_units = POOL_SIZE * int(draws)
    for s in todo_seeds:
        d = _concat([r["pool"][s] for r in res])
        d["order"] = np.stack([unit_order(s, t, n_units) for t in pair])
        save(f"pool_seed{s}.npz", d, ("pool", s))
    if do_val:
        save("val.npz", _concat([r["val"] for r in res]), "val")
    if do_test:
        d = _concat([r["test"] for r in res])
        if not np.array_equal(res[0]["test"]["fixture_bodies"], res[1]["test"]["fixture_bodies"]):
            raise RuntimeError("the two tasks have different fixtures")
        d["fixture_bodies"] = res[0]["test"]["fixture_bodies"]
        for k in ("scene_state", "fixture_pos", "fixture_quat"):
            for label, r in enumerate(res):
                d[f"{k}_{label}"] = r["test"][k]
        save("test.npz", d, "test")

    manifest["splits"] = {str(t): {"pool": r["pool_keys"], "val": r["val_keys"]} for t, r in zip(pair, res)}
    if spread_cm:
        redraws = manifest.setdefault("bowl_redraws", {})
        for t, r in zip(pair, res):
            redraws.setdefault(str(t), {}).update(
                {(f"pool_seed{k[1]}" if isinstance(k, tuple) else k): v for k, v in r["redraws"].items()})
        log("  bowl redraws (positions that would touch another object): "
            + "; ".join(f"task {t}: {v}" for t, v in redraws.items()))
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


# ---- loading ------------------------------------------------------------------------
def load_split(path):
    """Load one .npz file of a dataset into a dict of arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def subset(d, idx):
    return {k: d[k][idx] for k in IMAGE_FIELDS}


def training_indices(pool, n, m):
    """Rows of a pool file that make up the training set with n demos per task, the first m of them minority.

    Returns (row indices, minority flag per row). Majority demos use their own task's range, minority demos the other.
    """
    n_max = min(len(o) for o in pool["order"])  # 40 demos, or 40 * draws units (table-colour datasets)
    if not 0 <= m <= n <= n_max:
        raise ValueError(f"need 0 <= m <= n <= {n_max}, got n={n}, m={m}")
    idx, minority = [], []
    for label in (0, 1):
        chosen = pool["order"][label][:n]
        for rank, item in enumerate(chosen):
            is_min = rank < m
            view = 1 - label if is_min else label
            rows = np.flatnonzero((pool["label"] == label) & (pool["item"] == item) & (pool["view"] == view))
            idx.extend(rows)
            minority.extend([is_min] * len(rows))
    return np.asarray(idx), np.asarray(minority)
