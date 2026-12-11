"""
Compare the corrections of one 3DPW track side by side: the input (HMR2.0), CLOAF as in the paper
(every frame, plain J^+) and our version (only colliding frames, contact constraint), from the
.npz files written by eval_3dpw.py --out (notebook cell T).

  python scripts/compare_track.py --smpl data/body_models/smpl --key downtown_arguing_00/1 \
      --run "HMR2.0=results/eval_hmr2_f150.npz" \
      --run "CLOAF paper=results/eval_smooth_paper_successive_f150.npz" \
      --run "CLOAF ours=results/eval_smooth_ours_successive_f150.npz" \
      --out results/compare_arguing_1 [--gif]

Writes <out>.png: per frame (1) colliding vertices, (2) mean vertex distance to the input,
(3) mean vertex acceleration (jerkiness); frames changed by a method are shaded.
With --gif also <out>.gif: the bodies side by side, faces touching a colliding vertex in red.
Prints a summary, including the acceleration at the transitions between unchanged and changed
frames (the question of the project description: correcting every frame vs only colliding ones).
The bodies are shown and measured in their own frame (global rotation removed), with the
predicted shape.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloaf.body import SMPLBody  # noqa: E402


def accel_mm(v):
    """(N,V,3) vertices in m -> (N,) mean vertex acceleration in mm/frame^2 (0 at both ends)."""
    a = np.zeros(len(v))
    if len(v) >= 3:
        a[1:-1] = 1000 * np.linalg.norm(v[2:] - 2 * v[1:-1] + v[:-2], axis=-1).mean(-1)
    return a


def transitions(changed):
    """Frames next to a switch between unchanged and changed (both sides of the switch)."""
    sw = np.nonzero(changed[1:] != changed[:-1])[0]
    t = np.zeros(len(changed), bool)
    for s in sw:
        t[max(0, s - 1):s + 3] = True
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--key", required=True, help="track, e.g. downtown_arguing_00/1")
    ap.add_argument("--run", action="append", required=True,
                    help="NAME=eval.npz; the first one is the input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--every", type=int, default=2, help="GIF: every n-th frame")
    ap.add_argument("--frames", type=int, default=None, help="GIF: only the first n frames")
    ap.add_argument("--azim", type=float, default=90)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    runs = []
    for r in a.run:
        name, path = r.split("=", 1)
        d = np.load(path, allow_pickle=True)
        if a.key not in d.files:
            raise SystemExit(f"{a.key} not in {path}")
        runs.append((name, d[a.key].item()))
    n = min(len(x["body_pose"]) for _, x in runs)
    frames = np.asarray(runs[0][1]["frames"])[:n]

    body = SMPLBody(a.smpl, device=a.device)
    be = torch.as_tensor(runs[0][1]["betas"][:n], device=body.device, dtype=body.dtype)
    verts = []
    with torch.no_grad():
        for _, x in runs:
            bp = torch.as_tensor(x["body_pose"][:n], device=body.device, dtype=body.dtype)
            verts.append(body.vertices(bp, be).cpu().numpy())       # body frame
    counts = [np.asarray(x["counts"][:n]) for _, x in runs]
    v_in = verts[0]

    # transitions and changed frames of the LAST run, applied to every run, so the input's
    # acceleration at the same frames is the baseline
    ref_changed = np.abs(verts[-1] - v_in).max(axis=(1, 2)) > 1e-6
    tr = transitions(ref_changed)
    chg = ref_changed.copy()
    chg[[0, -1]] = False

    print(f"{a.key}: {n} frames, {ref_changed.sum()} changed by {runs[-1][0]}, {tr.sum()} transition frames")
    print(f"{'':14s} {'changed':>8s} {'Col@0':>6s} {'Col@8':>6s} {'Col@100':>7s} {'dist mm':>8s} "
          f"{'accel':>6s} {'accel@chg':>9s} {'accel@trans':>11s} {'max accel':>9s}")
    rows = []
    for (name, _), v, c in zip(runs, verts, counts):
        changed = np.abs(v - v_in).max(axis=(1, 2)) > 1e-6
        dist = 1000 * np.linalg.norm(v - v_in, axis=-1).mean(-1)
        acc = accel_mm(v)
        rows.append((name, changed, dist, acc, c))
        print(f"{name:14s} {changed.sum():8d} {100 * (c > 0).mean():5.1f}% {100 * (c > 8).mean():5.1f}% "
              f"{100 * (c > 100).mean():6.1f}% {dist.mean():8.1f} {acc[1:-1].mean():6.2f} "
              f"{(acc[chg].mean() if chg.any() else float('nan')):9.2f} "
              f"{(acc[tr].mean() if tr.any() else float('nan')):11.2f} {acc.max():9.2f}")
    print("dist: mean vertex distance to the input; accel: mean vertex acceleration (mm/frame^2);"
          " accel@chg / accel@trans: on the frames changed by / at the switches of the last run")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["0.4", "tab:orange", "tab:blue", "tab:green", "tab:red"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for k, (name, changed, dist, acc, c) in enumerate(rows):
        col = colors[k % len(colors)]
        axes[0].plot(frames, c, color=col, label=name, lw=1.2)
        if k:
            axes[1].plot(frames, dist, color=col, label=name, lw=1.2)
        axes[2].plot(frames, acc, color=col, label=name, lw=1.2)
    last_changed = rows[-1][1]                 # shade the frames changed by the last method
    for ax in axes:
        for f, ch in zip(frames, last_changed):
            if ch:
                ax.axvspan(f - 0.5, f + 0.5, color="tab:blue", alpha=0.08, lw=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("colliding vertices")
    axes[0].set_yscale("symlog", linthresh=10)
    axes[1].set_ylabel("distance to input (mm)")
    axes[2].set_ylabel("acceleration (mm/frame²)")
    axes[2].set_xlabel("frame")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{a.key}  (shaded: frames changed by {rows[-1][0]})", fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{a.out}.png", dpi=130)
    print(f"saved {a.out}.png")

    if a.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from render_gif import shade

        faces = body.faces.cpu().numpy()
        base, red = np.array([0.72, 0.80, 0.95]), np.array([0.95, 0.15, 0.12])
        idx = list(range(0, a.frames or n, a.every))
        inside = []
        with torch.no_grad():
            for v in verts:
                inside.append([body.inside(torch.as_tensor(v[i], device=body.device,
                                                           dtype=body.dtype)).cpu().numpy() for i in idx])
        m = len(runs)
        fig = plt.figure(figsize=(3.6 * m, 4.2))
        axs = [fig.add_subplot(1, m, i + 1, projection="3d") for i in range(m)]
        center = v_in.mean(1)

        def draw(j):
            i = idx[j]
            for k, ax in enumerate(axs):
                ax.cla()
                v = (verts[k][i] - center[i])[:, [0, 2, 1]]
                tri = v[faces]
                ins = inside[k][j]
                ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(tri, base, red, ins[faces].any(-1)),
                                                     edgecolors="none"))
                for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                    lim(-0.9, 0.9)
                ax.set_box_aspect((1, 1, 1))
                ax.view_init(elev=8, azim=a.azim)
                ax.axis("off")
                ax.set_title(f"{runs[k][0]}\nframe {int(frames[i])}, colliding {int(ins.sum())}", fontsize=9)
            print(f"\rGIF frame {j + 1}/{len(idx)}", end="", flush=True)

        anim = FuncAnimation(fig, draw, frames=len(idx))
        anim.save(f"{a.out}.gif", writer=PillowWriter(fps=max(1, 30 // a.every)))
        print(f"\nsaved {a.out}.gif")


if __name__ == "__main__":
    main()
