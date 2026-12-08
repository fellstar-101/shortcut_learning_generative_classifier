"""LIBERO-Spatial scenes: environment setup, demo loading, and controlled re-rendering.

Re-rendering a stored LIBERO demo correctly needs three things the dataset does not make
obvious. We found them on 2026-12-07 by comparing replays with the stored images.

1. Scene layout. The cabinet and stove are placed randomly (by 1-2 cm) in each demo. Their
   poses are in the demo's `model_file` XML, not in its `states` vector, because fixed
   bodies have no joints. `LiberoScene.load_layout` copies them into the simulator.
2. Image/state alignment. In the stored dataset, image t shows the scene *after* action t:
   LIBERO's create_dataset.py saves the state before each step and the image after it.
   Rendering from states[t] gives the scene *before* action t, which is the correct
   observation to pair with actions[t].
3. Renderer. Different OpenGL implementations (GPU/EGL vs. software/OSMesa) differ by about
   1/255 per pixel. Render all training and evaluation images with the same backend.

New scenes from LIBERO's fixed start states (init_files) need two more things (found 2026-12-07):

4. Settling. The stored start states are taken before physics settles: objects hover ~7 cm above the
   table and time is 0. The demos' first states are 0.25 s later, after 5 control steps. LIBERO's
   evaluation takes 5 all-zero steps; we take 4 zero steps and then one "open gripper" step
   (SETTLE_GRIPPER), which reproduces the demos' finger opening (0.0336 vs. 0.0340 m) better.
5. Fixture layout. env.reset() re-samples the cabinet/stove placement (1-2 cm). With robosuite's default
   hard reset it also rebuilds the whole model, which would undo our camera/table changes; we build the
   environment with hard_reset=False, so reset keeps the model and only re-samples the layout.
"""

import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LIBERO_ROOT = Path(os.environ.get("LIBERO_ROOT", REPO_ROOT / "third_party" / "LIBERO"))
HF_REPO_ID = "yifengzhu-hf/LIBERO-datasets"
SUITE = "libero_spatial"

_ORIENTATION_ATTRS = ("euler", "axisangle", "xyaxes", "zaxis")
# Gripper command for each of the 5 settling steps after loading a start state (see note 4 above).
SETTLE_GRIPPER = (0.0, 0.0, 0.0, 0.0, -1.0)


def _check_robosuite_file_logging():
    """Fail clearly if robosuite would log to /tmp/robosuite.log on import (see setup/setup_venv.sh).

    That fixed path fails with PermissionError on shared nodes where another user's file exists, so an unpatched
    environment would fail on some nodes only. Reads macros.py without importing robosuite.
    """
    import importlib.util

    spec = importlib.util.find_spec("robosuite")  # locates the package without running its __init__
    if spec is None or not spec.submodule_search_locations:
        return
    macros = Path(spec.submodule_search_locations[0]) / "macros.py"
    level = re.search(r"^FILE_LOGGING_LEVEL\s*=\s*(\S+)", macros.read_text(), re.M) if macros.exists() else None
    if level and level.group(1) != "None":
        raise RuntimeError(f"robosuite would write its log to the shared file /tmp/robosuite.log ({macros}); "
                           "re-run setup/setup_venv.sh, which switches that off")


def ensure_libero_importable():
    """Put the LIBERO clone on sys.path and write its config file non-interactively.

    Without the config file, LIBERO asks for a dataset path on stdin at first import,
    which would hang a batch job.
    """
    _check_robosuite_file_logging()
    if not (LIBERO_ROOT / "libero" / "libero" / "__init__.py").exists():
        raise FileNotFoundError(
            f"LIBERO not found at {LIBERO_ROOT}. Run setup/get_libero.sh, or set LIBERO_ROOT."
        )
    if str(LIBERO_ROOT) not in sys.path:
        sys.path.insert(0, str(LIBERO_ROOT))
    # Always use a project-local config, so we never overwrite ~/.libero/config.yaml or another
    # LIBERO setup on the same machine.
    cfg_dir = REPO_ROOT / ".libero_config"
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    bench = LIBERO_ROOT / "libero" / "libero"
    cfg = {
        "benchmark_root": str(bench),
        "bddl_files": str(bench / "bddl_files"),
        "init_states": str(bench / "init_files"),
        "datasets": str(REPO_ROOT / "data" / "libero"),
        "assets": str(bench / "assets"),
    }
    (cfg_dir / "config.yaml").write_text(yaml.dump(cfg))
    # robosuite picks EGL (GPU) by default on Linux; OSMesa (CPU) needs PyOpenGL told too.
    if os.environ.get("MUJOCO_GL") == "osmesa":
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")


def task_bddl_files():
    """The 10 LIBERO-Spatial task files, in alphabetical order.

    Task numbers used throughout the project (1-10) index this list; it matches the
    order of the dataset files on Hugging Face.
    """
    bench = LIBERO_ROOT / "libero" / "libero"
    files = sorted((bench / "bddl_files" / SUITE).glob("*.bddl"))
    if len(files) != 10:
        raise RuntimeError(f"expected 10 {SUITE} task files, found {len(files)}")
    return files


def task_name(task):
    """Task number (1-10) or name -> name (the .bddl stem)."""
    if isinstance(task, (int, np.integer)):
        return task_bddl_files()[int(task) - 1].stem
    return str(task)


def dataset_filename(task):
    """Path of a task's demo file inside the Hugging Face dataset repo."""
    return f"{SUITE}/{task_name(task)}_demo.hdf5"


def download_task(task, data_dir):
    """Download one task's demo file (0.5-0.75 GB) from Hugging Face; returns its local path."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(HF_REPO_ID, repo_type="dataset", filename=dataset_filename(task), local_dir=str(data_dir))
    )


def load_init_states(task):
    """LIBERO's 50 fixed start states for a task, (50, state_dim) float64. Unsettled: see note 4 above."""
    import torch  # the files are torch-pickled numpy arrays

    path = LIBERO_ROOT / "libero" / "libero" / "init_files" / SUITE / f"{task_name(task)}.pruned_init"
    return np.asarray(torch.load(path, weights_only=False))


def load_demo(h5file, key):
    """Read one demo from an open LIBERO hdf5 file."""
    g = h5file[f"data/{key}"]
    return {
        "states": g["states"][()],
        "actions": g["actions"][()],
        "model_file": g.attrs["model_file"],
        # Stored images are upside down (OpenGL convention) and one step ahead of `states`.
        "stored_agentview": g["obs/agentview_rgb"][()],
    }


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class LiberoScene:
    """One LIBERO-Spatial task with controls for camera azimuth, table colour and the distractor bowl."""

    def __init__(self, task, size=128, seed=0, camera="agentview"):
        ensure_libero_importable()
        from libero.libero.envs import OffScreenRenderEnv

        self.task = task_name(task)
        bddl = next(f for f in task_bddl_files() if f.stem == self.task)
        text = bddl.read_text()
        self.target = re.search(r"\(:obj_of_interest\s+([^\s)]+)", text).group(1)
        self.distractors = sorted(set(re.findall(r"akita_black_bowl_\d+", text)) - {self.target})

        self.size, self.camera = size, camera
        # hard_reset=False: reset() keeps the model (and our camera/table edits); see note 5 above.
        self.env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size,
                                      hard_reset=False)
        self.env.seed(seed)
        self.env.reset()
        self.sim = self.env.env.sim
        m = self.sim.model

        self._distractor_joints = [
            next(j for j in m.joint_names if j.startswith(name)) for name in self.distractors
        ]
        self._target_joint = next(j for j in m.joint_names if j.startswith(self.target + "_"))
        self._target_geoms = set(self.body_geom_ids(self.target + "_").tolist())
        self._body_pos0, self._body_quat0 = m.body_pos.copy(), m.body_quat.copy()

        self._cam = m.camera_name2id(camera)
        self._cam_pos0, self._cam_quat0 = m.cam_pos[self._cam].copy(), m.cam_quat[self._cam].copy()
        # Rotate the camera about the vertical axis through the table centre.
        self._pivot = self.sim.data.body_xpos[m.body_name2id("table")].copy()

        table_geoms = [g for g in range(m.ngeom) if "table" in (m.geom_id2name(g) or "") and m.geom_matid[g] >= 0]
        self._table_mats = sorted({int(m.geom_matid[g]) for g in table_geoms})
        self._mat_rgba0 = m.mat_rgba[self._table_mats].copy()
        self._mat_texid0 = m.mat_texid[self._table_mats].copy()

    # ---- scene controls -------------------------------------------------------------
    def fixture_bodies(self):
        """Root bodies of the fixtures LIBERO places at reset (cabinet, stove)."""
        return sorted(f.root_body for f in self.env.env.fixtures_dict.values())

    def get_fixture_layout(self):
        """Current fixture poses as {body: (pos[3], quat[4])}."""
        m = self.sim.model
        return {b: (m.body_pos[m.body_name2id(b)].copy(), m.body_quat[m.body_name2id(b)].copy())
                for b in self.fixture_bodies()}

    def set_fixture_layout(self, layout):
        m = self.sim.model
        for b, (pos, quat) in layout.items():
            m.body_pos[m.body_name2id(b)] = pos
            m.body_quat[m.body_name2id(b)] = quat

    def start_from_init_state(self, init_state, layout_seed):
        """Make a new scene the way LIBERO's evaluation does: reset (new fixture layout), load a stored start
        state, settle for 5 control steps. Returns (settled flattened state, fixture layout).

        Re-seeds numpy's global RNG for the reset (LIBERO's samplers use it) and restores it afterwards.
        """
        rng_state = np.random.get_state()
        np.random.seed(layout_seed)
        self.env.reset()
        np.random.set_state(rng_state)
        assert self.env.env.sim is self.sim, "environment was rebuilt; expected hard_reset=False"
        self.env.set_init_state(init_state)
        for g in SETTLE_GRIPPER:
            self.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g]))
        return self.sim.get_state().flatten(), self.get_fixture_layout()

    def load_layout(self, model_xml):
        """Copy body poses from a demo's stored scene XML (fixes the cabinet/stove placement).

        MuJoCo's saved XML omits pos when it is zero and quat when it is the identity,
        so missing attributes mean those defaults.
        """
        m = self.sim.model
        m.body_pos[:], m.body_quat[:] = self._body_pos0, self._body_quat0
        names = set(m.body_names)
        for b in ET.fromstring(model_xml).iter("body"):
            name = b.get("name")
            if name not in names:
                continue
            bid = m.body_name2id(name)
            m.body_pos[bid] = [float(v) for v in b.get("pos", "0 0 0").split()]
            if not any(b.get(a) for a in _ORIENTATION_ATTRS):
                m.body_quat[bid] = [float(v) for v in b.get("quat", "1 0 0 0").split()]

    def set_camera_azimuth(self, degrees):
        """Rotate the camera by `degrees` about the vertical axis through the table centre (0 = original view)."""
        r = np.deg2rad(degrees)
        rz = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
        pivot = np.array([self._pivot[0], self._pivot[1], 0.0])
        m = self.sim.model
        m.cam_pos[self._cam] = pivot + rz @ (self._cam_pos0 - pivot)
        m.cam_quat[self._cam] = _quat_mul(np.array([np.cos(r / 2), 0.0, 0.0, np.sin(r / 2)]), self._cam_quat0)

    def set_table_color(self, rgba=None):
        """Paint the table a flat colour (RGBA in [0, 1]); None restores the original wood texture."""
        m = self.sim.model
        m.mat_rgba[self._table_mats] = self._mat_rgba0
        m.mat_texid[self._table_mats] = self._mat_texid0
        if rgba is not None:
            m.mat_rgba[self._table_mats] = np.asarray(rgba, dtype=float)
            m.mat_texid[self._table_mats] = -1

    def target_contacts(self):
        """{body name: deepest contact distance (m, negative = penetration)} for the target bowl, current sim state."""
        m, d = self.sim.model, self.sim.data
        out = {}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._target_geoms) == (g2 in self._target_geoms):
                continue
            other = m.body_id2name(m.geom_bodyid[g2 if g1 in self._target_geoms else g1])
            out[other] = min(out.get(other, np.inf), float(c.dist))
        return out

    def shift_target(self, state, dxy, tol=5e-4):
        """The flattened state with the target bowl moved by dxy (m) in the table plane, or None if it would not rest
        the same way there.

        Height and orientation are kept, and no physics is run, so the result is valid only where the bowl sits on the
        same flat surface: the moved bowl must touch exactly the bodies it touched before (its support; not touching
        them would mean it floats) and may not sink deeper into them (beyond tol). Checked with the distractor bowl removed, as in every scene we use.
        (Dec 8 check: on the table and on the stove top, a bowl moved this way stays put, to < 0.1 mm, over 20
        control steps.)
        """
        self.set_state(state)
        before = self.target_contacts()
        self.set_state(state, hide_distractors=False)
        q = self.sim.data.get_joint_qpos(self._target_joint).copy()
        q[:2] += np.asarray(dxy, dtype=float)
        self.sim.data.set_joint_qpos(self._target_joint, q)
        self.sim.forward()
        new_state = self.sim.get_state().flatten()
        self.set_state(new_state)
        after = self.target_contacts()
        if set(after) != set(before) or any(after[b] < before[b] - tol for b in after):
            return None
        return new_state

    def target_xy(self, state):
        """Table-plane position (m) of the target bowl in a flattened state."""
        self.set_state(state)
        return self.sim.data.get_joint_qpos(self._target_joint)[:2].copy()

    # ---- rendering ------------------------------------------------------------------
    def set_state(self, state, hide_distractors=True):
        """Load a flattened MuJoCo state (optionally with the distractor bowl moved below the floor) and forward."""
        self.sim.set_state_from_flattened(state)
        if hide_distractors:
            for j in self._distractor_joints:
                self.sim.data.set_joint_qpos(j, np.array([0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0]))
        self.sim.forward()

    def render_state(self, state, hide_distractors=True):
        """Render a flattened MuJoCo state with the current camera/table settings.

        Returns an upright (H, W, 3) uint8 image. The distractor bowl is moved out of view
        (below the floor) for rendering only, as in Xing et al.
        """
        self.set_state(state, hide_distractors)
        img = self.sim.render(width=self.size, height=self.size, camera_name=self.camera)
        return np.ascontiguousarray(img[::-1])

    def render_segmentation(self):
        """Per-pixel geom id (-1 = background) of the *current* sim state, upright, (H, W) int32.

        Call after set_state() or render_state(), with the same camera settings.
        """
        seg = self.sim.render(width=self.size, height=self.size, camera_name=self.camera, segmentation=True)
        seg = seg[::-1]
        geom = np.where(seg[..., 0] == 5, seg[..., 1], -1)  # 5 = mjOBJ_GEOM
        return np.ascontiguousarray(geom.astype(np.int32))

    def body_geom_ids(self, prefix):
        """Ids of all geoms that belong to bodies whose name starts with `prefix` (e.g. 'akita_black_bowl_1')."""
        m = self.sim.model
        return np.array([g for g in range(m.ngeom) if m.body_id2name(m.geom_bodyid[g]).startswith(prefix)], dtype=int)

    def body_xpos(self, name):
        """World position of a body in the current sim state."""
        return self.sim.data.body_xpos[self.sim.model.body_name2id(name)].copy()

    def project(self, points):
        """Project world points (N, 3) to (col, row) pixel coordinates in the upright image, plus depth.

        Uses the current camera pose and the camera's vertical field of view (square images).
        Returns (cols, rows, depth); depth > 0 means in front of the camera.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        d = self.sim.data
        cam_pos, cam_mat = d.cam_xpos[self._cam], d.cam_xmat[self._cam].reshape(3, 3)
        pc = (pts - cam_pos) @ cam_mat  # camera frame: x right, y up, looking along -z
        depth = -pc[:, 2]
        f = 0.5 * self.size / np.tan(np.deg2rad(self.sim.model.cam_fovy[self._cam]) / 2)
        cols = 0.5 * self.size + f * pc[:, 0] / depth
        rows = 0.5 * self.size - f * pc[:, 1] / depth
        return cols, rows, depth

    def close(self):
        self.env.close()
