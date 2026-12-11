"""Mug-vs-bowl planner datasets: a Waterbirds-like shortcut task in a LIBERO scene (session 4, Dec 11).

The planner sees one image and predicts which object is on the table: a mug (label 0) or a bowl (label 1). Both are
generated procedurally, one fresh object per image pair (src/slgc/procgen.py), so the core cue is shape, never the
identity of a few training objects. The spurious cue is the table's colour, exactly as in the table-colour setting
(src/slgc/planner_data.py): orange (colour 0, "view" 0) goes with the mug and blue (colour 1) with the bowl, except
for m counterexample units per class; each unit is rendered in both colours (a matched pair, mirrored shade offsets),
so a training set (n, m) is a selection from the pool (planner_data.training_indices) and training, selection and
metrics are unchanged. A conflict image is a mug on blue or a bowl on orange.

Scene (fixed before the pilots' results; Dec 11, plan section 5.14):
- LIBERO-Spatial task 2's scene. Hidden below the floor: both black bowls, the ramekin, the plate, the cabinet and the
  stove (with its knob). Kept: the robot at one of LIBERO's settled start states, the cookie box, and a static
  LIBERO-Object item in the stove's place (default: butter, a small flat box, so the target is the largest object in
  most scenes; with the stove the discriminative planner learned shape only on some seeds, plan 5.14).
- The generated object, the distractor and the cookie box are placed at random non-overlapping positions (footprint
  circles, 1 cm gap) uniform in one disc on the table (REGION: centre of LIBERO's layout region, nearer the camera,
  radius 18 cm), with random yaw; the object is placed first.
- Camera: agentview (45 deg vertical field of view), rotated about the table centre to an azimuth uniform in
  [35, 55] deg (shared by both classes, a nuisance).
- A unit's layout is redrawn until the object is >= 85% unoccluded and inside the frame with a 1 px margin; the
  number of redraws is stored per image.

Rendering like LIBERO: robosuite hides collision geoms (group 0) through its render context and hides debug sites by
their alpha at reset; neither is in the XML, so a model recompiled from LIBERO's XML would draw them (green robot,
grey cabinet, red burner rings). MugBowlScene copies the geom groups, switches all site groups off and copies the
site colours (Dec 11: renders then match LIBERO's demo frames). Footprints use rendered geoms only (the stove's
visible base box was missed by a collision filter before).

Splits: pool units are drawn per training seed (a seed is a fresh dataset draw plus a unit order); validation units
use VAL_SEED and test units TEST_SEED unless another test seed is given (a fresh test set). Robot start states: pool
from LIBERO's start states 0-39, validation 40-44, test 45-49. Each unit's draws (azimuth, shade, start state,
object, layout) come from its own random stream keyed by (purpose 7, split, seed, label, unit); with labels 0/1 these
never coincide with the table-colour datasets' streams (keyed by task numbers 1-10).

Files (the planner-data format, so scripts/train_planner.py and scripts/train_gen_planner.py run unchanged):
pool_seed{s}.npz (with "order"), val.npz, test.npz, each holding images (N, H, W, 3) uint8, label, view (the
colour), azimuth, item (the unit), table_rgb, and extra fields target_px (visible object pixels at render size),
target_xy (object footprint centre, m) and redraws; {file}_objects.json with every unit's object description,
shape parameters, start state and layout; manifest.json (configuration, renderer, image hashes).

Training and evaluation images must be rendered on beehive GPUs (EGL); CPU (OSMesa) renders are development-only.
"""

import gc
import hashlib
import json
import os
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from . import procgen
from .libero_scene import LiberoScene, _quat_mul, ensure_libero_importable, load_init_states
from .planner_data import TABLE_COLOURS, TABLE_SHADE, TEST_SEED, VAL_SEED, gl_info, shade_offset, table_rgb, unit_order

SCENE_TASK = 2  # LIBERO-Spatial task whose scene (robot start states, table, cookie box) is used
DISTRACTOR = "butter"
AZIMUTHS = (35.0, 55.0)  # deg, shared by both classes
REGION = ((-0.11, 0.03), 0.18)  # disc of footprint centres: centre (x, y) and radius, m
GAP = 0.01  # minimum gap between footprint circles, m
CAMERA, FOVY = "agentview", 45.0
MIN_VISIBLE = 0.85
N_POOL, N_VAL, N_TEST = 200, 100, 50  # default units per class
BATCH = 40  # generated objects per compiled model
SPLIT_STATES = {"pool": range(0, 40), "val": range(40, 45), "test": range(45, 50)}
KIND = {"pool": 0, "val": 1, "test": 2}
_UNIT = 7  # first word of each unit's random-stream key
_ORDER_TASK = 900  # unit order: planner_data.unit_order(seed, 900 + label, n)

HIDE = ["akita_black_bowl_1_joint0", "akita_black_bowl_2_joint0", "glazed_rim_porcelain_ramekin_1_joint0",
        "plate_1_joint0"]
COOKIES_JOINT, COOKIES_BODY = "cookies_1_joint0", "cookies_1_main"
STOVE, KNOB, CABINET, ROBOT = "flat_stove_1_main", "flat_stove_1_button", "wooden_cabinet_1_main", "robot0_base"
TABLE_TOP_Z = 0.875 + 0.025


def mugbowl_dirname(distractor=DISTRACTOR, n_test=N_TEST, test_seed=TEST_SEED):
    name = f"mugbowl_{distractor}"
    name += f"_t{n_test}" if int(n_test) != N_TEST else ""
    return name + (f"_test{test_seed}" if int(test_seed) != TEST_SEED else "")


def unit_rng(split, seed, label, unit):
    return np.random.default_rng([_UNIT, KIND[split], int(seed), int(label), int(unit)])


def _qz(deg):
    r = np.deg2rad(deg) / 2
    return np.array([np.cos(r), 0.0, 0.0, np.sin(r)])


def _rot2(deg):
    r = np.deg2rad(deg)
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])


class MugBowlScene:
    """Task 2's scene with fixtures hidden, a static distractor item, and batches of generated objects."""

    def __init__(self, size=128, distractor=DISTRACTOR):
        self.size = size
        self.sc = LiberoScene(SCENE_TASK, size=size)
        self.states = [self.sc.start_from_init_state(s0, layout_seed=1000 + k)[0]
                       for k, s0 in enumerate(load_init_states(SCENE_TASK))]
        self.layout = self.sc.get_fixture_layout()
        self.base_xml, self.distractor = self._with_distractor(self.sc.env.env.model.get_xml(), distractor)
        self.gl = None
        self.restarts = 0

    @staticmethod
    def _with_distractor(xml, kind):
        """Add a LIBERO-Object item as a static body (joints removed) on the table at the origin; layouts move it."""
        ensure_libero_importable()
        from libero.libero.envs.objects import get_object_dict

        obj = get_object_dict()[kind](name=f"{kind}_1")
        body, asset = obj.get_obj(), (obj.get_asset() if hasattr(obj, "get_asset") else obj.asset)
        for j in body.findall(".//joint") + body.findall(".//freejoint"):
            for parent in body.iter():
                if j in list(parent):
                    parent.remove(j)
        root = ET.fromstring(xml)
        root.find("asset").extend(list(asset))
        body.set("pos", f"0.0 0.0 {0.90 - float(obj.bottom_offset[2]):.4f}")
        root.find("worldbody").append(body)
        return ET.tostring(root, encoding="unicode"), body.get("name")

    # ---- a compiled model holding a batch of generated objects (all hidden) ----
    def compile(self, objs):
        from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

        # The simulator and its render context reference each other, so an old batch's simulator is freed only by
        # the cycle collector, which rarely runs here: without this, ~1.2 GiB per batch accumulated.
        self.sim = self.m = self.d = None
        gc.collect()
        root = ET.fromstring(self.base_xml)
        asset, world = root.find("asset"), root.find("worldbody")
        for i, o in enumerate(objs):
            body = ET.SubElement(world, "body", name=f"gen{i}", pos="0 0 -5")
            for part, f in o["meshes"]:
                ET.SubElement(asset, "texture", name=f"gen{i}_{part}_tex", type="2d", file=o["tex"][part])
                ET.SubElement(asset, "material", name=f"gen{i}_{part}_mat", texture=f"gen{i}_{part}_tex",
                              reflectance="0.5", texrepeat="1 1", texuniform="false", shininess=f"{o['shin']:.2f}")
                ET.SubElement(asset, "mesh", name=f"gen{i}_{part}", file=f)
                ET.SubElement(body, "geom", type="mesh", mesh=f"gen{i}_{part}", material=f"gen{i}_{part}_mat",
                              contype="0", conaffinity="0", group="1")
        sim = MjSim.from_xml_string(ET.tostring(root, encoding="unicode"))
        sim.add_render_context(MjRenderContextOffscreen(sim, device_id=-1))
        m = sim.model
        # Render like LIBERO (module docstring): geom groups copied, site groups off (segmentation renders draw sites
        # even when transparent), site colours copied for completeness.
        ectx, ctx, em = self.sc.sim._render_context_offscreen, sim._render_context_offscreen, self.sc.sim.model
        for k in range(len(ectx.vopt.geomgroup)):
            ctx.vopt.geomgroup[k] = ectx.vopt.geomgroup[k]
        for k in range(len(ctx.vopt.sitegroup)):
            ctx.vopt.sitegroup[k] = 0
        for s in range(em.nsite):
            m.site_rgba[m.site_name2id(em.site_id2name(s))] = em.site_rgba[s]
        for b, (pos, quat) in self.layout.items():
            m.body_pos[m.body_name2id(b)], m.body_quat[m.body_name2id(b)] = pos, quat
        self.sim, self.m, self.d, self.objs = sim, m, sim.data, objs
        self.cam = m.camera_name2id(CAMERA)
        self.table_mats = sorted({int(m.geom_matid[g]) for g in range(m.ngeom)
                                  if "table" in (m.geom_id2name(g) or "") and m.geom_matid[g] >= 0})
        for b in (CABINET, KNOB, STOVE):  # the knob looks like a small dark cup at 84 px; the stove is replaced
            bid = m.body_name2id(b)
            m.body_pos[bid] = m.body_pos[bid] + np.array([0.0, 0.0, -5.0])
        # rest poses and footprints of the cookie box and the distractor, from start state 0
        self.set_state(self.states[0])
        q = self.d.get_joint_qpos(COOKIES_JOINT).copy()
        c, r = self._footprint(m.body_name2id(COOKIES_BODY))
        self.rest = {"cookies": dict(z=q[2], quat=q[3:].copy(), off=c - q[:2], r=r)}
        did = m.body_name2id(self.distractor)
        c, r = self._footprint(did)
        self.rest["distractor"] = dict(z=m.body_pos[did][2], quat=m.body_quat[did].copy(),
                                       off=c - self.d.body_xpos[did][:2], r=r)
        for i in range(len(objs)):
            v = self._body_verts(m.body_name2id(f"gen{i}"))
            lo, hi = v[:, :2].min(0), v[:, :2].max(0)
            c = (lo + hi) / 2
            objs[i]["fp"] = dict(off=c, r=float(np.linalg.norm(v[:, :2] - c, axis=1).max()), minz=float(v[:, 2].min()))
        self.gen_geoms = [set(np.flatnonzero(m.geom_bodyid == m.body_name2id(f"gen{i}")).tolist())
                          for i in range(len(objs))]
        self.sim.forward()

    def _body_verts(self, bid):
        """Mesh vertices of a (static, unrotated) generated body in its body frame."""
        m, out = self.m, []
        for g in np.flatnonzero(m.geom_bodyid == bid):
            mid = m.geom_dataid[g]
            vert = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            out.append(vert @ R.reshape(3, 3).T + m.geom_pos[g])
        return np.concatenate(out)

    def _footprint(self, root_bid):
        """World-xy footprint centre and radius of the rendered geoms under a top-level body (current state)."""
        m, d, pts = self.m, self.d, []
        vopt = self.sim._render_context_offscreen.vopt
        for g in range(m.ngeom):
            grp = int(m.geom_group[g])
            rendered = grp < 6 and vopt.geomgroup[grp] and m.geom_rgba[g][3] > 0
            if m.body_rootid[m.geom_bodyid[g]] != root_bid or not rendered or d.geom_xpos[g][2] < 0.5:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                vert = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(vert @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
                pts.append(corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            else:
                rb = m.geom_rbound[g]
                pts.append(d.geom_xpos[g] + np.array([[rb, rb, 0], [-rb, -rb, 0]]))
        p = np.concatenate(pts)[:, :2]
        c = (p.min(0) + p.max(0)) / 2
        return c, float(np.linalg.norm(p - c, axis=1).max())

    # ---- scene state ----
    def set_state(self, state):
        self.sim.set_state_from_flattened(state)
        for j in HIDE:
            self.d.set_joint_qpos(j, np.array([0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0]))
        self.sim.forward()

    def sample_layout(self, rng, i, region=REGION):
        """Footprint centres (uniform in the disc, no overlaps) and yaws: object first, then distractor, cookie box."""
        (cx, cy), R = region
        items = [("target", self.objs[i]["fp"]["r"]), ("distractor", self.rest["distractor"]["r"]),
                 ("cookies", self.rest["cookies"]["r"])]
        for _ in range(1000):
            placed = {}
            for name, r in items:
                for _ in range(200):
                    rr, th = R * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                    c = np.array([cx + rr * np.cos(th), cy + rr * np.sin(th)])
                    if all(np.linalg.norm(c - c2) >= r + r2 + GAP for c2, r2 in placed.values()):
                        break
                else:
                    break
                placed[name] = (c, r)
            if len(placed) == len(items):
                return {k: (v[0], float(rng.uniform(0, 360))) for k, v in placed.items()}
            self.restarts += 1
        raise RuntimeError("no layout found")

    def apply(self, state, i, layout):
        m, d = self.m, self.d
        self.set_state(state)
        for k in range(len(self.objs)):
            m.body_pos[m.body_name2id(f"gen{k}")] = (0.0, 0.0, -5.0)
        c, yaw = layout["cookies"]
        rs = self.rest["cookies"]
        d.set_joint_qpos(COOKIES_JOINT, np.r_[c - _rot2(yaw) @ rs["off"], rs["z"], _quat_mul(_qz(yaw), rs["quat"])])
        c, yaw = layout["distractor"]
        rs, did = self.rest["distractor"], m.body_name2id(self.distractor)
        m.body_pos[did] = np.r_[c - _rot2(yaw) @ rs["off"], rs["z"]]
        m.body_quat[did] = _quat_mul(_qz(yaw), rs["quat"])
        c, yaw = layout["target"]
        fp, bid = self.objs[i]["fp"], m.body_name2id(f"gen{i}")
        m.body_pos[bid] = np.r_[c - _rot2(yaw) @ fp["off"], TABLE_TOP_Z - fp["minz"]]
        m.body_quat[bid] = _qz(yaw)
        self.sim.forward()

    # ---- camera, colour, rendering ----
    def set_camera(self, azimuth, fovy=FOVY):
        r = np.deg2rad(azimuth)
        rz = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
        pivot = np.array([self.sc._pivot[0], self.sc._pivot[1], 0.0])
        self.m.cam_pos[self.cam] = pivot + rz @ (self.sc._cam_pos0 - pivot)
        self.m.cam_quat[self.cam] = _quat_mul(np.array([np.cos(r / 2), 0.0, 0.0, np.sin(r / 2)]), self.sc._cam_quat0)
        self.m.cam_fovy[self.cam] = fovy
        self.sim.forward()

    def set_table(self, rgb):
        self.m.mat_rgba[self.table_mats] = [*rgb, 1.0]
        self.m.mat_texid[self.table_mats] = -1

    def render(self):
        img = np.ascontiguousarray(self.sim.render(width=self.size, height=self.size, camera_name=CAMERA)[::-1])
        if self.gl is None:
            self.gl = gl_info()
        return img

    def target_pixels(self, i):
        seg = self.sim.render(width=self.size, height=self.size, camera_name=CAMERA, segmentation=True)[::-1]
        geom = np.where(seg[..., 0] == 5, seg[..., 1], -1)  # object type 5 = geom
        return np.isin(geom, list(self.gen_geoms[i]))

    def visibility(self, i):
        """(visible pixels, unoccluded pixels, inside the frame) of object i in the current camera view."""
        m = self.m
        vis = self.target_pixels(i)
        moved = (self.distractor, ROBOT)
        saved = {k: m.body_pos[m.body_name2id(k)].copy() for k in moved}
        q = self.d.get_joint_qpos(COOKIES_JOINT).copy()
        for k in moved:
            m.body_pos[m.body_name2id(k)] = saved[k] + np.array([0.0, 0.0, -5.0])
        self.d.set_joint_qpos(COOKIES_JOINT, np.r_[q[:2], q[2] - 5.0, q[3:]])
        self.sim.forward()
        alone = self.target_pixels(i)
        for k in moved:
            m.body_pos[m.body_name2id(k)] = saved[k]
        self.d.set_joint_qpos(COOKIES_JOINT, q)
        self.sim.forward()
        ys, xs = np.nonzero(alone)
        inside = alone.sum() > 0 and ys.min() >= 1 and xs.min() >= 1 and ys.max() <= self.size - 2 and \
            xs.max() <= self.size - 2
        return int(vis.sum()), int(alone.sum()), bool(inside)

    def place_visible(self, rng, state, i, azimuth, max_tries=200):
        """Draw layouts until object i is inside the frame and >= MIN_VISIBLE unoccluded: (layout, pixels, redraws)."""
        self.set_camera(azimuth)
        for t in range(max_tries):
            layout = self.sample_layout(rng, i)
            self.apply(state, i, layout)
            vis, alone, inside = self.visibility(i)
            if inside and vis >= MIN_VISIBLE * alone:
                return layout, vis, t
        raise RuntimeError("no visible layout")


def build_mugbowl_dataset(out_dir, seeds, *, n_pool=N_POOL, n_val=N_VAL, n_test=N_TEST, test_seed=TEST_SEED,
                          size=128, distractor=DISTRACTOR, work_dir=None, overwrite=False, log=print):
    """Render a mug-vs-bowl dataset into out_dir (module docstring): pool_seed{s}.npz for each seed, val.npz and
    test.npz, n_* units per class each (every unit in both colours). Files that exist are kept unless overwrite.
    work_dir: where the generated meshes and textures of a batch are written (default out_dir/.work; on a cluster,
    node-local disk)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "pair": [0, 1], "tasks": ["mug", "bowl"], "shortcut": "table", "core": "shape", "scene_task": SCENE_TASK,
        "distractor": distractor, "camera": CAMERA, "fovy": FOVY, "azimuths": list(AZIMUTHS),
        "region": [REGION[0][0], REGION[0][1], REGION[1]], "gap": GAP, "min_visible": MIN_VISIBLE,
        "colours": [list(c) for c in TABLE_COLOURS], "shade": TABLE_SHADE, "size": int(size),
        "n_pool": int(n_pool), "n_val": int(n_val), "n_test": int(n_test), "val_seed": VAL_SEED,
        "test_seed": int(test_seed),
    }
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"config": cfg, "files": {}}
    if manifest["config"] != cfg:
        raise ValueError(f"{out_dir} holds a dataset with a different configuration:\n"
                         f"  existing {manifest['config']}\n  requested {cfg}")
    todo = [(f"pool_seed{s}.npz", "pool", n_pool, int(s)) for s in seeds] + \
           [("val.npz", "val", n_val, VAL_SEED), ("test.npz", "test", n_test, int(test_seed))]
    todo = [t for t in todo if overwrite or t[0] not in manifest["files"] or not (out_dir / t[0]).exists()]
    if not todo:
        log(f"{out_dir}: all requested files exist")
        return manifest
    log(f"{out_dir}: rendering {[t[0] for t in todo]}")

    work = Path(work_dir) if work_dir else out_dir / ".work"
    work.mkdir(parents=True, exist_ok=True)
    scene = MugBowlScene(size=size, distractor=distractor)
    t0 = time.time()
    for name, split, n_units, s in todo:
        units = [(lab, u) for lab in (0, 1) for u in range(n_units)]
        rows = {k: [] for k in ("images", "label", "view", "azimuth", "item", "table_rgb", "target_px", "target_xy",
                                "redraws")}
        meta = []
        for b0 in range(0, len(units), BATCH):
            batch = units[b0:b0 + BATCH]
            rngs = [unit_rng(split, s, lab, u) for lab, u in batch]
            draws = []  # each stream: azimuth, shade, start state, then the object, then the layouts
            for rng in rngs:
                az = float(rng.uniform(*AZIMUTHS))
                j = shade_offset(rng, TABLE_SHADE)
                st = int(rng.choice(list(SPLIT_STATES[split])))
                draws.append((az, j, st))
            objs = [procgen.make_object(rng, lab, str(work / f"{split}_{lab}_{u}")) for (lab, u), rng in zip(batch, rngs)]
            scene.compile(objs)
            for i, ((lab, u), rng, (az, j, st)) in enumerate(zip(batch, rngs, draws)):
                layout, vis, tries = scene.place_visible(rng, scene.states[st], i, az)
                for view in (0, 1):
                    rgb = table_rgb(view, j, TABLE_COLOURS)
                    scene.set_table(rgb)
                    rows["images"].append(scene.render())
                    rows["label"].append(lab)
                    rows["view"].append(view)
                    rows["azimuth"].append(az)
                    rows["item"].append(u)
                    rows["table_rgb"].append(rgb)
                    rows["target_px"].append(vis)
                    rows["target_xy"].append(layout["target"][0])
                    rows["redraws"].append(tries)
                meta.append(dict(label=lab, unit=u, kind=objs[i]["kind"], desc=objs[i]["desc"],
                                 params=objs[i]["params"], state=st, azimuth=az, redraws=tries,
                                 layout={k: [float(v[0][0]), float(v[0][1]), v[1]] for k, v in layout.items()}))
            for f in work.iterdir():
                f.unlink()
            done = b0 + len(batch)
            if done % 200 == 0 or done == len(units):
                log(f"  {name}: {done}/{len(units)} units, {time.time() - t0:.0f} s")
        d = {
            "images": np.stack(rows["images"]).astype(np.uint8),
            "label": np.asarray(rows["label"], dtype=np.int64), "view": np.asarray(rows["view"], dtype=np.int64),
            "azimuth": np.asarray(rows["azimuth"], dtype=np.float32), "item": np.asarray(rows["item"], dtype=np.int64),
            "table_rgb": np.asarray(rows["table_rgb"], dtype=np.float32),
            "target_px": np.asarray(rows["target_px"], dtype=np.int64),
            "target_xy": np.asarray(rows["target_xy"], dtype=np.float32),
            "redraws": np.asarray(rows["redraws"], dtype=np.int64),
        }
        if split == "pool":
            d["order"] = np.stack([unit_order(s, _ORDER_TASK + lab, n_units) for lab in (0, 1)])
        np.savez_compressed(out_dir / name, **d)
        (out_dir / f"{name[:-4]}_objects.json").write_text(json.dumps(meta))
        manifest["files"][name] = {"rows": int(len(d["label"])),
                                   "sha256": hashlib.sha256(np.ascontiguousarray(d["images"]).tobytes()).hexdigest(),
                                   "renderer": scene.gl, "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
                                   "redraws": int(d["redraws"].sum()), "target_px_min": int(d["target_px"].min())}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        log(f"  wrote {name}: {len(d['label'])} images; redraws {int(d['redraws'].sum())}, object pixels median "
            f"mug {np.median(d['target_px'][d['label'] == 0]):g} / bowl {np.median(d['target_px'][d['label'] == 1]):g},"
            f" min {int(d['target_px'].min())}")
    shutil.rmtree(work)
    log(f"  layout restarts: {scene.restarts}; {time.time() - t0:.0f} s")
    return manifest
