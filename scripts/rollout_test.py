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
              "smooth_target": make_field("smooth_target"), "point_target": make_field("point_target")}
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


if __name__ == "__main__":
    main()
