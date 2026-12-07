"""Survey candidate LIBERO-Spatial tasks across camera azimuths, to choose the task pair and viewpoint ranges.

For each task it renders the first frame of every demo (distractor bowl hidden) at each azimuth and measures,
from the simulator's segmentation:
  - how many pixels of the target bowl are visible, and how close the bowl is to the image border;
  - where the bowl appears in the image (its centroid), which shows how viewpoint and bowl position mix;
  - how many pixels of the plate and ramekin are visible.
From every frame of every demo (projection only, no rendering) it measures whether the gripper and the plate stay
inside the image, which matters for a policy that has to see the arm.

Outputs (in --out):
  first_frames.png   contact sheet: rows = task x demo, columns = azimuth
  mid_episode.png    frames through one demo per task (rows = azimuth, columns = time)
  resolution.png     bowl and ramekin at 128 px and at 84 px (resized), with enlarged crops
  survey_plots.png   bowl visibility, bowl image position, and gripper-in-frame fraction vs. azimuth
  survey.npz, survey_summary.csv   the numbers behind the plots

Example (CPU, development only; ~5 min with 3 workers):
    MUJOCO_GL=osmesa python scripts/viewpoint_survey.py --tasks 2 6 9
"""
import argparse
import csv
import multiprocessing as mp
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slgc.libero_scene import REPO_ROOT, LiberoScene, dataset_filename, load_demo  # noqa: E402

TARGET = "akita_black_bowl_1"
PLATE = "plate_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"
GRIP_SITE = "gripper0_grip_site"


def demo_keys(f):
    return sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))


def survey_task(args):
    task, azimuths, data_dir, size, sheet_demos, mid_azimuths, n_mid, n_demos = args
    scene = LiberoScene(task, size=size)
    m = scene.sim.model
    ids = {k: scene.body_geom_ids(p) for k, p in [("bowl", TARGET), ("plate", PLATE), ("ramekin", RAMEKIN)]}
    grip_site = m.site_name2id(GRIP_SITE)
    plate_body = m.body_name2id(PLATE + "_main")

    path = data_dir / dataset_filename(task)
    A = len(azimuths)
    out = {"azimuths": np.array(azimuths)}
    with h5py.File(path, "r") as f:
        keys = demo_keys(f)[:n_demos]
        D = len(keys)
        bowl_px = np.zeros((D, A), int)
        plate_px = np.zeros((D, A), int)
        ramekin_px = np.zeros((D, A), int)
        bowl_centroid = np.full((D, A, 2), np.nan)  # (col, row)
        bowl_margin = np.full((D, A), np.nan)  # min distance (px) from bowl mask to the image border
        grip_in_frame = np.zeros((D, A))  # fraction of trajectory frames with the grip site inside the image
        plate_in_frame = np.zeros((D, A))
        grip_margin = np.zeros((D, A))  # worst-case margin of the grip site over the trajectory (px; <0 = outside)
        lengths = np.zeros(D, int)
        bowl_xyz = np.zeros((D, 3))
        sheet, mid = {}, {}

        for di, key in enumerate(keys):
            demo = load_demo(f, key)
            states = demo["states"]
            lengths[di] = len(states)
            scene.load_layout(demo["model_file"])

            # positions along the whole trajectory (no rendering): gripper and plate
            grip_w, plate_w = np.zeros((len(states), 3)), np.zeros((len(states), 3))
            for t, s in enumerate(states):
                scene.set_state(s)
                grip_w[t] = scene.sim.data.site_xpos[grip_site]
                plate_w[t] = scene.sim.data.body_xpos[plate_body]
            scene.set_state(states[0])
            bowl_xyz[di] = scene.body_xpos(TARGET + "_main")

            for ai, az in enumerate(azimuths):
                scene.set_camera_azimuth(az)
                img = scene.render_state(states[0])
                seg = scene.render_segmentation()
                mask = np.isin(seg, ids["bowl"])
                bowl_px[di, ai] = mask.sum()
                plate_px[di, ai] = np.isin(seg, ids["plate"]).sum()
                ramekin_px[di, ai] = np.isin(seg, ids["ramekin"]).sum()
                if mask.any():
                    rr, cc = np.nonzero(mask)
                    bowl_centroid[di, ai] = cc.mean(), rr.mean()
                    bowl_margin[di, ai] = min(rr.min(), cc.min(), size - 1 - rr.max(), size - 1 - cc.max())
                for w, frac in [(grip_w, grip_in_frame), (plate_w, plate_in_frame)]:
                    c, r, dep = scene.project(w)
                    margin = np.minimum.reduce([c, r, size - 1 - c, size - 1 - r])
                    margin[dep <= 0] = -size
                    frac[di, ai] = (margin >= 0).mean()
                    if w is grip_w:
                        grip_margin[di, ai] = margin.min()
                if di in sheet_demos:
                    sheet[(di, az)] = img

            if di in sheet_demos[:1]:
                frames = np.linspace(0, len(states) - 1, n_mid).round().astype(int)
                for az in mid_azimuths:
                    scene.set_camera_azimuth(az)
                    for t in frames:
                        mid[(az, int(t))] = scene.render_state(states[t])
                mid["frames"] = frames
                # resolution check images at a few azimuths
                res = {}
                for az in [-30, 0, 30]:
                    scene.set_camera_azimuth(az)
                    img = scene.render_state(states[0])
                    seg = scene.render_segmentation()
                    res[az] = (img, np.isin(seg, ids["bowl"]), np.isin(seg, ids["ramekin"]))
                mid["res"] = res
    scene.close()
    out.update(
        task=task, bowl_px=bowl_px, plate_px=plate_px, ramekin_px=ramekin_px, bowl_centroid=bowl_centroid,
        bowl_margin=bowl_margin, grip_in_frame=grip_in_frame, plate_in_frame=plate_in_frame, grip_margin=grip_margin,
        lengths=lengths, bowl_xyz=bowl_xyz, sheet=sheet, mid=mid,
    )
    return out


# ---- figures --------------------------------------------------------------------------------------------------
def label(img, text, h=14):
    """Return an image with a text strip on top."""
    strip = Image.new("RGB", (img.width, h), (255, 255, 255))
    ImageDraw.Draw(strip).text((2, 1), text, fill=(0, 0, 0))
    canvas = Image.new("RGB", (img.width, img.height + h), (255, 255, 255))
    canvas.paste(strip, (0, 0))
    canvas.paste(img, (0, h))
    return canvas


def grid(rows, row_labels, col_labels, size, pad=2, left=70):
    """rows: list of lists of (H, W, 3) uint8 arrays."""
    nr, nc = len(rows), len(rows[0])
    W = left + nc * (size + pad)
    H = 16 + nr * (size + pad)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for j, cl in enumerate(col_labels):
        d.text((left + j * (size + pad) + 2, 2), cl, fill=(0, 0, 0))
    for i, row in enumerate(rows):
        y = 16 + i * (size + pad)
        d.text((2, y + size // 2 - 6), row_labels[i], fill=(0, 0, 0))
        for j, im in enumerate(row):
            canvas.paste(Image.fromarray(im), (left + j * (size + pad), y))
    return canvas


def resize(img, s):
    return np.asarray(Image.fromarray(img).resize((s, s), Image.BILINEAR))


def crop_zoom(img, mask, half, zoom):
    """Crop a square of side 2*half around the mask centroid and enlarge it with nearest-neighbour."""
    H = img.shape[0]
    if not mask.any():
        return np.full((2 * half * zoom, 2 * half * zoom, 3), 255, np.uint8)
    rr, cc = np.nonzero(mask)
    r0 = int(np.clip(round(rr.mean()) - half, 0, H - 2 * half))
    c0 = int(np.clip(round(cc.mean()) - half, 0, H - 2 * half))
    crop = img[r0:r0 + 2 * half, c0:c0 + 2 * half]
    return np.asarray(Image.fromarray(crop).resize((2 * half * zoom,) * 2, Image.NEAREST))


def make_figures(results, args):
    out = args.out
    size = args.size
    az = list(results[0]["azimuths"])

    # contact sheet of first frames
    rows, labels = [], []
    for r in results:
        for di in args.sheet_demos:
            rows.append([r["sheet"][(di, a)] for a in az])
            labels.append(f"task {r['task']} demo {di}")
    grid(rows, labels, [f"{a:+d}" for a in az], size).save(out / "first_frames.png")

    # mid-episode frames
    blocks = []
    for r in results:
        frames = r["mid"]["frames"]
        rows = [[r["mid"][(a, int(t))] for t in frames] for a in args.mid_azimuths]
        g = grid(rows, [f"az {a:+d}" for a in args.mid_azimuths], [f"t={t}" for t in frames], size)
        blocks.append(label(g, f"task {r['task']}, demo {args.sheet_demos[0]} (frames through the demo)", h=16))
    Wm = max(b.width for b in blocks)
    canvas = Image.new("RGB", (Wm, sum(b.height for b in blocks)), (255, 255, 255))
    y = 0
    for b in blocks:
        canvas.paste(b, (0, y))
        y += b.height
    canvas.save(out / "mid_episode.png")

    # resolution check
    rows, labels = [], []
    for r in results:
        for a, (img, bmask, rmask) in r["mid"]["res"].items():
            small = resize(img, 84)
            small_up = np.asarray(Image.fromarray(small).resize((size, size), Image.NEAREST))
            bm84 = np.asarray(Image.fromarray(bmask.astype(np.uint8) * 255).resize((84, 84), Image.NEAREST)) > 0
            rm84 = np.asarray(Image.fromarray(rmask.astype(np.uint8) * 255).resize((84, 84), Image.NEAREST)) > 0
            rows.append([
                img, small_up,
                crop_zoom(img, bmask, 16, 4)[: size, : size], crop_zoom(small, bm84, 11, 6)[: size, : size],
                crop_zoom(img, rmask, 16, 4)[: size, : size], crop_zoom(small, rm84, 11, 6)[: size, : size],
            ])
            labels.append(f"task {r['task']} az {a:+d}")
    grid(rows, labels, ["128 px", "84 px", "bowl @128", "bowl @84", "ramekin @128", "ramekin @84"],
         size).save(out / "resolution.png")

    # plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, r in enumerate(results):
        c = colors[k]
        ax[0, 0].plot(az, np.median(r["bowl_px"], 0), color=c, label=f"task {r['task']} (median)")
        ax[0, 0].plot(az, r["bowl_px"].min(0), color=c, ls="--", label=f"task {r['task']} (min over demos)")
        ax[0, 1].plot(az, np.nanmin(r["bowl_margin"], 0), color=c, label=f"task {r['task']}")
        ax[1, 1].plot(az, r["grip_in_frame"].min(0), color=c, label=f"task {r['task']} gripper (worst demo)")
        ax[1, 1].plot(az, r["plate_in_frame"].min(0), color=c, ls=":", label=f"task {r['task']} plate (worst demo)")
        cen = np.nanmean(r["bowl_centroid"], 0)
        ax[1, 0].plot(cen[:, 0], cen[:, 1], "-", color=c, alpha=0.5)
        sc = ax[1, 0].scatter(cen[:, 0], cen[:, 1], c=az, cmap="coolwarm", s=25, edgecolors=c, linewidths=1.2)
        for a, (x, y) in zip(az, cen):
            if a % 30 == 0:
                ax[1, 0].annotate(f"{a:+d}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax[1, 0].plot([], [], color=c, label=f"task {r['task']}")
    ax[0, 0].set(xlabel="azimuth (deg)", ylabel="visible bowl pixels (128x128)", title="Target bowl visibility, first frame")
    ax[0, 1].axhline(0, color="k", lw=0.5)
    ax[0, 1].set(xlabel="azimuth (deg)", ylabel="px", title="Bowl distance to image border (worst demo)")
    ax[1, 0].set(xlim=(0, size), ylim=(size, 0), xlabel="column", ylabel="row",
                 title="Bowl centroid in the image vs. azimuth (colour = azimuth)")
    ax[1, 0].set_aspect("equal")
    fig.colorbar(sc, ax=ax[1, 0], label="azimuth (deg)")
    ax[1, 1].set(xlabel="azimuth (deg)", ylabel="fraction of frames inside image",
                 title="Gripper / plate in frame over the whole demo", ylim=(-0.05, 1.05))
    for a in ax.flat:
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "survey_plots.png", dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=int, nargs="+", default=[2, 6, 9])
    p.add_argument("--azimuths", type=int, nargs=3, default=[-90, 90, 10], metavar=("START", "STOP", "STEP"),
                   help="inclusive range in degrees")
    p.add_argument("--demos", type=int, default=50, help="number of demos per task to measure")
    p.add_argument("--sheet-demos", type=int, nargs="+", default=[0, 1])
    p.add_argument("--mid-azimuths", type=int, nargs="+", default=[-60, -30, 0, 30, 60, 90])
    p.add_argument("--n-mid", type=int, default=6, help="frames per demo in mid_episode.png")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "libero")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "viewpoint_survey")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a0, a1, st = args.azimuths
    azimuths = list(range(a0, a1 + 1, st))

    jobs = [(t, azimuths, args.data_dir, args.size, args.sheet_demos, args.mid_azimuths, args.n_mid, args.demos)
            for t in args.tasks]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(survey_task, jobs)

    np.savez_compressed(
        args.out / "survey.npz",
        **{f"t{r['task']}_{k}": v for r in results for k, v in r.items() if isinstance(v, np.ndarray)},
    )
    with open(args.out / "survey_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "azimuth", "bowl_px_median", "bowl_px_min", "bowl_margin_min", "bowl_col_mean",
                    "bowl_row_mean", "plate_px_median", "ramekin_px_median", "grip_in_frame_min",
                    "plate_in_frame_min", "grip_margin_min"])
        for r in results:
            for ai, a in enumerate(azimuths):
                w.writerow([r["task"], a, int(np.median(r["bowl_px"][:, ai])), int(r["bowl_px"][:, ai].min()),
                            f"{np.nanmin(r['bowl_margin'][:, ai]):.0f}",
                            f"{np.nanmean(r['bowl_centroid'][:, ai, 0]):.1f}",
                            f"{np.nanmean(r['bowl_centroid'][:, ai, 1]):.1f}",
                            int(np.median(r["plate_px"][:, ai])), int(np.median(r["ramekin_px"][:, ai])),
                            f"{r['grip_in_frame'][:, ai].min():.2f}", f"{r['plate_in_frame'][:, ai].min():.2f}",
                            f"{r['grip_margin'][:, ai].min():.0f}"])
    for r in results:
        L = r["lengths"]
        print(f"task {r['task']}: {len(L)} demos, length mean {L.mean():.1f} sd {L.std():.1f} "
              f"[{L.min()}, {L.max()}]; bowl xyz mean {r['bowl_xyz'].mean(0).round(3)} "
              f"sd {r['bowl_xyz'].std(0).round(3)}")
    make_figures(results, args)
    print(f"saved figures and numbers to {args.out}")


if __name__ == "__main__":
    main()
