"""
Training the motion field network on AMASS (Sec. 3, "Network Architecture and Training").

Training tricks (the paper says all of them are needed, Supp. B):
  1. Use the linear interpolation Θ~(t) = Θ0 + t (Θ1-Θ0) instead of Θ(t)
     -> no ODE solve needed, an M-step cumulative sum is enough.
  2. Trajectory loss (Eq. 9): L = 1/M Σ_m || X(Θ_{0->t_m}) - X(Θ~(t_m)) ||^2
  3. Input Δt = t1 - t, output scaled by the average expected speed.
  4. Consecutive poses, Δt_max = 1.

Usage:
  python scripts/prepare_amass.py --amass_root data/amass --out data/amass_smpl_30fps.npz
  python -m cloaf.train --smpl data/body_models/smpl --amass data/amass_smpl_30fps.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .body import SMPLBody, pinv_solve
from .model import MotionField, save_field


# ---------------------------------------------------------------------- #
def prepare_amass(amass_root, out_path, target_fps=30, max_files=None):
    """AMASS (SMPL+H npz) -> a single npz: body_pose (N,69), seq_id (N,).
    amass_root: one folder or a list of folders (e.g. ["data/amass/ACCAD", "data/amass/CMU"]).
    AMASS 'poses' is 156-dim (SMPL+H): [0:3] global, [3:66] 21 body joints,
    [66:] hand joints. SMPL joints 22-23 (hands) are set to zero."""
    import glob, os
    roots = [amass_root] if isinstance(amass_root, (str, os.PathLike)) else list(amass_root)
    poses, seq = [], []
    files = []
    for root in roots:
        found = sorted(glob.glob(os.path.join(root, "**/*.npz"), recursive=True))
        found = [f for f in found if not f.endswith("shape.npz")]
        if max_files is not None:
            found = found[:max_files]
        if not found:
            raise FileNotFoundError(f"no AMASS .npz files under {root}")
        print(f"{root}: {len(found)} files")
        files += found
    for i, f in enumerate(files):
        d = np.load(f)
        if "poses" not in d:
            continue
        fps = float(d["mocap_framerate"] if "mocap_framerate" in d else d["mocap_frame_rate"])
        step = max(1, int(round(fps / target_fps)))
        p = d["poses"][::step]
        body = np.concatenate([p[:, 3:66], np.zeros((len(p), 6))], 1)
        poses.append(body.astype(np.float32))
        seq.append(np.full(len(p), i, dtype=np.int32))
    # TODO: the paper's split is unknown; hold out a few sub-datasets for validation.
    np.savez(out_path, body_pose=np.concatenate(poses), seq_id=np.concatenate(seq))
    return int(sum(len(p) for p in poses))


class PairSampler:
    """(Θ0, Θ1) pairs from the same sequence, 1..max_gap frames apart."""
    def __init__(self, path, max_gap=4, device="cuda"):
        d = np.load(path)
        self.pose = torch.as_tensor(d["body_pose"], device=device)
        self.seq = torch.as_tensor(d["seq_id"], device=device)
        self.max_gap = max_gap

    def __call__(self, B):
        N = len(self.pose)
        while True:
            i = torch.randint(0, N - self.max_gap, (B,), device=self.pose.device)
            g = torch.randint(1, self.max_gap + 1, (B,), device=self.pose.device)
            ok = self.seq[i] == self.seq[i + g]
            if ok.all():
                return self.pose[i], self.pose[i + g]
            # simple rejection sampling: drop pairs that cross a sequence boundary
            i, g = i[ok], g[ok]
            if len(i) >= B // 2:
                return self.pose[i], self.pose[i + g]


# ---------------------------------------------------------------------- #
def trajectory_loss(body, net, th0, th1, S=1000, M=10, jac_method="fd", own_state=False):
    """Eq. 9. own_state=False: the field is evaluated on the straight path Θ~(t_m) (teacher
    forcing, the first version). own_state=True: on the network's own integrated pose
    Θ_{0->t_m}, as when CLOAF is used (Euler integration with M steps). The inputs are detached
    (no gradient through the earlier steps' effect on the inputs): with the full gradient the
    training diverged to NaN within 200 iterations."""
    B = th0.shape[0]
    sample = body.sample_surface(S)
    th0, th1 = th0.to(body.dtype), th1.to(body.dtype)
    with torch.no_grad():
        x1 = body.points(th1, sample).float()

    theta = th0                    # Θ_{0->t_0}
    loss = 0.0
    for m in range(M):
        t = m / M
        th_lin = th0 + t * (th1 - th0)                         # Θ~(t_m)
        th_in = theta.detach() if own_state else th_lin
        with torch.no_grad():
            x_in = body.points(th_in, sample)
            J = body.jacobian(th_in, sample, method=jac_method)
        dt = torch.full((B,), 1.0 - t, device=th0.device)
        f = net(x_in.float(), th_in.float(), th1.float(), dt, x_target=x1)
        dtheta = pinv_solve(J, f.reshape(B, -1))               # differentiable through f
        theta = theta + dtheta / M                             # Euler step
        th_lin_next = th0 + (m + 1) / M * (th1 - th0)
        x_pred = body.points(theta, sample)                    # X(Θ_{0->t_{m+1}})
        with torch.no_grad():
            x_ref = body.points(th_lin_next, sample)
        loss = loss + ((x_pred - x_ref) ** 2).sum(-1).mean()
    return loss / M


def velocity_loss(body, net, th0, th1, S=1000, noise=0.05, jac_method="fd", betas_std=0.0, target_noise=0.0):
    """Closed-loop alternative to Eq. 9 (not in the paper). At a random time t on the straight
    path, optionally moved off the path by Gaussian pose noise (std U(0,1)*noise rad per
    parameter), the field must give the velocity that leads straight from the CURRENT pose to
    Θ1 in the remaining time: v* = J(Θ) (Θ1 - Θ) / (1 - t). Each state is supervised on its own,
    so the field also learns to correct deviations, which the teacher-forced trajectory loss
    never shows it. Loss relative to |v*|^2 per sample (zero field = 1)."""
    B = th0.shape[0]
    sample = body.sample_surface(S)
    th0, th1 = th0.to(body.dtype), th1.to(body.dtype)
    if target_noise:
        # targets off the mocap distribution, as HMR2.0 predictions are (often with deep
        # self-intersections): Gaussian pose noise with std U(0,1)*target_noise rad per parameter
        th1 = th1 + target_noise * torch.rand(B, 1, device=th1.device, dtype=th1.dtype) * torch.randn_like(th1)
    t = 0.9 * torch.rand(B, device=th0.device, dtype=th0.dtype)        # dt >= 0.1 (DT_MIN)
    th = th0 + t[:, None] * (th1 - th0)
    if noise:
        th = th + noise * torch.rand(B, 1, device=th.device, dtype=th.dtype) * torch.randn_like(th)
    dt = 1.0 - t
    # random body shapes (as predicted by HMR2.0 on 3DPW); 0 = mean shape only
    be = betas_std * torch.randn(B, 10, device=th.device, dtype=th.dtype) if betas_std else None
    with torch.no_grad():
        x = body.points(th, sample, be)
        x1 = body.points(th1, sample, be)
        J = body.jacobian(th, sample, be, method=jac_method)
        v_star = (J @ ((th1 - th) / dt[:, None])[..., None])[..., 0].reshape(B, -1, 3).float()
    f = net(x.float(), th.float(), th1.float(), dt.float(), x_target=x1.float())
    err = ((f - v_star) ** 2).sum(-1).mean(-1)
    return (err / (v_star ** 2).sum(-1).mean(-1).clamp_min(1e-12)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--amass", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--S", type=int, default=1000)
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--iters", type=int, default=200_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="checkpoints/field.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop after this many minutes and save (time budget)")
    ap.add_argument("--max_gap", type=int, default=4, help="max frame gap between Θ0 and Θ1")
    ap.add_argument("--precision", default="float32", choices=["float32", "float64"],
                    help="SMPL/Jacobian precision during training. The paper uses float64, but on a "
                         "T4 float64 is ~30x slower; float32 + forward-mode AD is accurate enough here")
    ap.add_argument("--jac", default=None, choices=["fd", "jacfwd"],
                    help="Jacobian method (default: jacfwd for float32, fd for float64)")
    ap.add_argument("--own_state", action="store_true",
                    help="evaluate the field on its own integrated pose (as in use), not on the "
                         "straight path between the poses (teacher forcing)")
    ap.add_argument("--fixed_pairs", type=int, default=0,
                    help="overfit test: train on this many fixed pose pairs only (0 = all data). If the "
                         "loss does not get far below the zero-field loss printed at the start, the "
                         "network cannot fit even a few pairs (a model or code problem, not too little training)")
    ap.add_argument("--loss", default="traj", choices=["traj", "velocity"],
                    help="traj = Eq. 9 (trajectory, teacher forcing unless --own_state); velocity = "
                         "closed-loop velocity matching on noisy states (see velocity_loss)")
    ap.add_argument("--state_noise", type=float, default=0.05,
                    help="--loss velocity: max pose noise (rad per parameter)")
    ap.add_argument("--betas_std", type=float, default=0.0,
                    help="--loss velocity: random body shapes with this std (0 = mean shape)")
    ap.add_argument("--target_noise", type=float, default=0.0,
                    help="--loss velocity: max pose noise on the target Θ1 (rad per parameter), so that "
                         "the field also sees unusual, self-intersecting targets as from HMR2.0")
    ap.add_argument("--body_ff", default="high", choices=["high", "low"],
                    help="Fourier features of the pose inputs: high = 20 frequencies up to 2^6 pi (first "
                         "version), low = 4 frequencies pi..2pi (smooth in the pose)")
    ap.add_argument("--delta", action="store_true",
                    help="also give the network the pose direction Θ1-Θ(t) (see MotionField)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>.state (network, optimizer, iteration)")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    state_path, log_path = a.out + ".state", a.out + ".log.csv"

    dtype = torch.float32 if a.precision == "float32" else torch.float64
    jac = a.jac or ("jacfwd" if a.precision == "float32" else "fd")
    if a.precision == "float32" and jac == "fd":
        print("warning: finite differences in float32 are inaccurate; use --jac jacfwd")
    body = SMPLBody(a.smpl, device=a.device, dtype=dtype)
    print(f"training with {a.precision}, Jacobian: {jac}, batch {a.batch}, M {a.M}, S {a.S}"
          f"{', field on its own state' if a.own_state else ''}, loss {a.loss}"
          f"{f' (state noise {a.state_noise}, betas std {a.betas_std}, target noise {a.target_noise})' if a.loss == 'velocity' else ''}", flush=True)
    cfg = dict(delta=a.delta, **(dict(body_n_freq=4, body_log2=1.0) if a.body_ff == "low" else {}))
    net = MotionField(**cfg).to(a.device)
    print(f"network: {net.config}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sampler = PairSampler(a.amass, max_gap=a.max_gap, device=a.device)
    if a.fixed_pairs:
        torch.manual_seed(0)                # the same pairs again with --resume
        th0s, th1s = [], []
        while sum(len(x) for x in th0s) < a.fixed_pairs:
            x0, x1 = sampler(a.batch)
            th0s.append(x0); th1s.append(x1)
        F0, F1 = torch.cat(th0s)[:a.fixed_pairs], torch.cat(th1s)[:a.fixed_pairs]

        def sampler(B):                     # noqa: F811  random batch from the fixed pairs
            i = torch.randint(0, len(F0), (B,), device=F0.device)
            return F0[i], F1[i]
        zero = lambda x, *args, **kw: torch.zeros_like(x)
        with torch.no_grad():
            z = trajectory_loss(body, zero, F0[:32], F1[:32], a.S, a.M, jac_method=jac).item()
        print(f"overfit test on {a.fixed_pairs} fixed pairs; zero-field loss on them {z:.3e} "
              f"(point target is ~0.06x of this)", flush=True)

    start = 0
    if a.resume and Path(state_path).exists():
        st = torch.load(state_path, map_location=a.device)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        for g in opt.param_groups:          # --lr on the command line wins over the saved value
            g["lr"] = a.lr
        start = st["it"] + 1
        print(f"resumed from {state_path} at iteration {start}, lr {a.lr}")
    elif not Path(log_path).exists() or not a.resume:
        Path(log_path).write_text("iteration,loss,seconds\n")

    def save(it):
        save_field(net, a.out)               # config + weights: what the scripts load
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it}, state_path)

    t0 = time.time()
    running = []
    n_skipped = 0
    it = start
    for it in range(start, a.iters):
        th0, th1 = sampler(a.batch)
        if a.loss == "velocity":
            loss = velocity_loss(body, net, th0, th1, a.S, a.state_noise, jac_method=jac, betas_std=a.betas_std,
                                 target_noise=a.target_noise)
        else:
            loss = trajectory_loss(body, net, th0, th1, a.S, a.M, jac_method=jac, own_state=a.own_state)
        opt.zero_grad()
        ok = bool(torch.isfinite(loss))       # one bad batch must not destroy the network
        if ok:
            loss.backward()
            ok = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)))
        if ok:
            opt.step()
            running.append(loss.item())
        else:
            n_skipped += 1
            if n_skipped <= 5 or n_skipped % 100 == 0:
                print(f"it {it}: non-finite loss or gradient, batch skipped ({n_skipped} so far)", flush=True)
        if it - start < 100 and it % 10 == 0 and it > start:
            print(f"it {it:6d}  loss {loss.item():.3e}  ({time.time() - t0:.0f}s, "
                  f"{(time.time() - t0) / (it - start):.2f} s/it)", flush=True)
        if it % 100 == 0 and running:
            avg = sum(running) / len(running)
            running = []
            print(f"it {it:6d}  loss(avg100) {avg:.3e}  ({time.time() - t0:.0f}s)", flush=True)
            with open(log_path, "a") as fh:
                fh.write(f"{it},{avg:.6e},{time.time() - t0:.0f}\n")
        if it % 200 == 0:                    # Colab can disconnect at any time
            save(it)
        if a.minutes is not None and time.time() - t0 > 60 * a.minutes:
            print(f"time budget reached after {it + 1 - start} iterations")
            break
    save(it)
    print(f"saved {a.out} (iteration {it})")


if __name__ == "__main__":
    main()
