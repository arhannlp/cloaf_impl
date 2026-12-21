"""
Does the field reach the target when it is actually integrated (as on 3DPW)?

loss_reference.py measures the training loss, where the network is always evaluated on the
straight path between Θ0 and Θ1 (teacher forcing). On 3DPW the network is integrated freely
(cloaf_solve, RK4, 10 steps) and sees its own states. This script does the same on AMASS pairs
and reports the mean vertex distance to the target pose (mm) after the integration.

Starts:  gapG : Θ0 = the AMASS pose G frames before Θ1
         rest : Θ0 = rest pose (what CLOAF falls back to on 3DPW)
Shapes:  --betas_std 0 = mean shape (as in training); > 0 = random shapes, as predicted by HMR2.0

  python scripts/rollout_test.py --smpl data/body_models/smpl --amass data/amass_smpl_30fps.npz \
      --field checkpoints/field.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloaf.body import SMPLBody  # noqa: E402
from cloaf.integrate import cloaf_solve  # noqa: E402
from cloaf.pipeline import make_field  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--amass", required=True)
    ap.add_argument("--field", required=True, help="checkpoint path")
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--gaps", type=int, nargs="*", default=[4, 30])
    ap.add_argument("--betas_std", type=float, nargs="*", default=[0.0, 1.0])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--method", default="rk4", choices=["rk4", "euler"],
                    help="euler with 10 steps = exactly the time points seen in training (t = 0, 0.1, ...)")
    ap.add_argument("--fixed_pairs", type=int, default=0,
                    help="use the pairs of the overfit test (cloaf.train --fixed_pairs N --max_gap G "
                         "--batch B): same seed, same sampler; starts: the pair's own Θ0 and the rest pose")
    ap.add_argument("--max_gap", type=int, default=30, help="with --fixed_pairs: as in training")
    ap.add_argument("--eval_pairs", type=int, default=16, help="with --fixed_pairs: evaluate the first n")
    ap.add_argument("--batch", type=int, default=16, help="with --fixed_pairs: as in training")
    ap.add_argument("--sensitivity", action="store_true",
                    help="only: how much does the field's output change when Θ(t) moves by 0.01 rad?")
    ap.add_argument("--tf_check", action="store_true",
                    help="only: the training loss and the end-point distance with the field evaluated on "
                         "the straight path (as in training) vs on its own pose (as in use), Euler M steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    body = SMPLBody(a.smpl, device=a.device)
    d = np.load(a.amass)
    pose, seq = torch.as_tensor(d["body_pose"]), np.asarray(d["seq_id"])
    rng = np.random.default_rng(0)
    G = max(a.gaps)
    idx = [i for i in rng.choice(len(pose) - G, 20 * a.pairs, replace=False)
           if seq[i] == seq[i + G]][:a.pairs]
    if a.fixed_pairs:                       # the pairs drawn in cloaf.train --fixed_pairs
        from cloaf.train import PairSampler
        sampler = PairSampler(a.amass, max_gap=a.max_gap, device=a.device)
        torch.manual_seed(0)
        th0s, th1s = [], []
        while sum(len(x) for x in th0s) < a.fixed_pairs:
            x0, x1 = sampler(a.batch)
            th0s.append(x0); th1s.append(x1)
        F0, F1 = torch.cat(th0s)[:a.fixed_pairs], torch.cat(th1s)[:a.fixed_pairs]
        a.betas_std = [0.0]
    fields = {"network": make_field(a.field, device=a.device),
              "net smoothed": make_field("smooth:" + a.field, device=a.device),
              "smooth_target": make_field("smooth_target"), "point_target": make_field("point_target")}
    if a.tf_check:
        return tf_check(body, fields, F1 if a.fixed_pairs else None, F0 if a.fixed_pairs else None,
                        pose, idx, G, a)
    if a.sensitivity:
        return sensitivity(body, fields, F1 if a.fixed_pairs else None, F0 if a.fixed_pairs else None,
                           pose, seq, idx, G, a)
    opts = dict(method=a.method, options=dict(step_size=1.0 / a.steps))
    dev, f64 = body.device, body.dtype

    print(f"{min(a.eval_pairs, a.fixed_pairs) if a.fixed_pairs else len(idx)} AMASS pairs, {a.method} {a.steps} steps; mean vertex distance to the target (mm)")
    print(f"{'start':8s} {'betas std':>9s} {'before':>8s} " + " ".join(f"{k:>14s}" for k in fields))
    for bstd in a.betas_std:
        g = torch.Generator().manual_seed(1)
        starts = ["pair", "rest"] if a.fixed_pairs else [f"gap{G_}" for G_ in a.gaps] + ["rest"]
        for start in starts:
            res = {k: [] for k in fields}
            before = []
            for i in (range(min(a.eval_pairs, a.fixed_pairs)) if a.fixed_pairs else idx):
                if a.fixed_pairs:
                    th1 = F1[i:i + 1].to(dev, f64)
                    th0 = torch.zeros_like(th1) if start == "rest" else F0[i:i + 1].to(dev, f64)
                else:
                    th1 = pose[i + G:i + G + 1].to(dev, f64)
                    th0 = (torch.zeros_like(th1) if start == "rest"
                           else pose[i + G - int(start[3:]):i + G - int(start[3:]) + 1].to(dev, f64))
                be = (bstd * torch.randn(1, 10, generator=g, dtype=f64)).to(dev) if bstd else None
                with torch.no_grad():
                    v1 = body.vertices(th1, be)
                    before.append((body.vertices(th0, be) - v1).norm(dim=-1).mean().item())
                    for k, f in fields.items():
                        traj, _ = cloaf_solve(body, f, th0, th1, 1000, be, None, **opts)
                        res[k].append((body.vertices(traj[-1], be) - v1).norm(dim=-1).mean().item())
            print(f"{start:8s} {bstd:9.1f} {1000 * np.mean(before):8.1f} "
                  + " ".join(f"{1000 * np.mean(v):14.1f}" for v in res.values()), flush=True)


def tf_check(body, fields, F1, F0, pose, idx, G, a):
    """Is the training loss a faithful measure of what happens in use?
    tf  : the field sees the straight-path pose Θ~(t_m) (teacher forcing, = cloaf.train)
    own : the field sees its own integrated pose (= use; Euler instead of RK4)
    loss: Eq. 9 as in training, relative to the zero field. end: mean vertex distance to Θ1 (mm).
    tf end small but own end large -> the network relies on being exactly on the path.
    tf end large although the loss is low -> the loss does not measure reaching the target."""
    from cloaf.body import pinv_solve
    dev, f64 = body.device, body.dtype
    if F1 is not None:
        n = min(a.eval_pairs, len(F1))
        th0, th1 = F0[:n].to(dev, f64), F1[:n].to(dev, f64)
    else:
        th1 = torch.stack([pose[i + G] for i in idx]).to(dev, f64)
        th0 = torch.stack([pose[i] for i in idx]).to(dev, f64)
    B, M = len(th0), a.steps
    g = torch.Generator(device=body.device).manual_seed(0)
    sample = body.sample_surface(1000, generator=g)
    zero = lambda x, *args, **kw: torch.zeros_like(x)
    with torch.no_grad():
        x1 = body.points(th1, sample)
        v1 = body.vertices(th1)

        def run(f, own):
            theta, loss, ends = th0, 0.0, []
            for m in range(M):
                t = m / M
                th_lin = th0 + t * (th1 - th0)
                th_in = theta if own else th_lin
                x = body.points(th_in, sample)
                J = body.jacobian(th_in, sample)
                dt = torch.full((B,), 1.0 - t, device=dev)
                v = f(x.float(), th_in.float(), th1.float(), dt.float(), x_target=x1.float()).to(f64)
                theta = theta + pinv_solve(J, v.reshape(B, -1)) / M
                x_ref = body.points(th0 + (m + 1) / M * (th1 - th0), sample)
                loss = loss + ((body.points(theta, sample) - x_ref) ** 2).sum(-1).mean().item()
            end = 1000 * (body.vertices(theta) - v1).norm(dim=-1).mean().item()
            return loss / M, end

        l0, e0 = run(zero, False)
        print(f"{B} pairs, Euler {M} steps; zero field: loss {l0:.3e}, end {e0:.1f} mm")
        print(f"{'field':14s} {'loss tf':>8s} {'end tf mm':>9s} {'loss own':>8s} {'end own mm':>10s}")
        for k, f in fields.items():
            lt, et = run(f, False)
            lo, eo = run(f, True)
            print(f"{k:14s} {lt / l0:7.3f}x {et:9.1f} {lo / l0:7.3f}x {eo:10.1f}", flush=True)


def sensitivity(body, fields, F1, F0, pose, seq, idx, G, a):
    """Relative change of the output |f(Θ+δ) - f(Θ)| / |f(Θ)| at t = 0.5 on the straight path,
    for random pose changes δ of 0.01 rad per parameter (about the change between two 30 fps
    frames). A field that is smooth in the pose (smooth_target, point_target) changes by a few %;
    a much larger change means the network's output is unusable away from its training states."""
    from cloaf.body import pinv_solve
    dev, f64 = body.device, body.dtype
    sample = body.sample_surface(1000)
    if F1 is not None:
        n = min(a.eval_pairs, len(F1))
        th0, th1 = F0[:n].to(dev, f64), F1[:n].to(dev, f64)
    else:
        th1 = torch.stack([pose[i + G] for i in idx]).to(dev, f64)
        th0 = torch.stack([pose[i] for i in idx]).to(dev, f64)
    t = 0.5
    th = th0 + t * (th1 - th0)
    B = len(th)
    dt = torch.full((B,), 1 - t, device=dev)
    g = torch.Generator(device="cpu").manual_seed(2)
    print(f"{B} pairs, output change for a pose change of eps rad per parameter (relative, %)")
    print(f"{'eps':>6s} " + " ".join(f"{k:>14s}" for k in fields) + "   (pose velocity J^+ f, same)")
    with torch.no_grad():
        x1 = body.points(th1, sample)
        x = body.points(th, sample)
        J = body.jacobian(th, sample)
        base = {k: f(x.float(), th.float(), th1.float(), dt.float(), x_target=x1.float()).to(f64)
                for k, f in fields.items()}
        for eps in [0.001, 0.01, 0.05]:
            d = eps * torch.randn(th.shape, generator=g, dtype=f64).to(dev)
            thp = th + d
            xp = body.points(thp, sample)
            Jp = body.jacobian(thp, sample)
            out, outp = [], []
            for k, f in fields.items():
                fp = f(xp.float(), thp.float(), th1.float(), dt.float(), x_target=x1.float()).to(f64)
                out.append(100 * ((fp - base[k]).norm(dim=(1, 2)) / base[k].norm(dim=(1, 2))).mean().item())
                w = pinv_solve(J, base[k].reshape(B, -1))
                wp = pinv_solve(Jp, fp.reshape(B, -1))
                outp.append(100 * ((wp - w).norm(dim=-1) / w.norm(dim=-1)).mean().item())
            print(f"{eps:6.3f} " + " ".join(f"{v:13.1f}%" for v in out)
                  + "   " + " ".join(f"{v:.1f}%" for v in outp), flush=True)


if __name__ == "__main__":
    main()
