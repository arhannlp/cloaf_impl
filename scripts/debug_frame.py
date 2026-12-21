"""
Why does a correction blow up? Re-run one frame of a 3DPW track step by step.

Θ1 = the input (HMR2.0) pose of frame k, Θ0 = a start pose (the corrected output of frame k-1,
or the input of frame k-1), integrated with RK4 (10 steps) for every combination of
  field      : the given checkpoint (smoothed and raw) and smooth_target
  projection : contact constraint (ours, 5 cm) and plain J^+ (paper)
and prints, per run, the distance to the target after every step (mm), the largest change of a
pose parameter in one step (rad) and the colliding vertices at the end.

  python scripts/debug_frame.py --smpl data/body_models/smpl --key downtown_arguing_00/1 --frame 5 \
      --input results/eval_hmr2_f150.npz --output results/eval_net_ours_quick.npz --field ckpt.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloaf.body import SMPLBody  # noqa: E402
from cloaf.integrate import CLOAFODE  # noqa: E402
from cloaf.pipeline import make_field  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--input", required=True, help="eval npz with the input (HMR2.0) poses")
    ap.add_argument("--output", default=None, help="eval npz with the corrected poses (start = its frame k-1)")
    ap.add_argument("--field", required=True, help="checkpoint")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--damping", type=float, nargs="*", default=[1e-10],
                    help="projection damping values to compare (relative)")
    ap.add_argument("--damp_target", action="store_true")
    ap.add_argument("--drift", type=int, default=0,
                    help="only: for the first n frames, output vs input in vertex space (mm) and in "
                         "pose-parameter space (rad): a large parameter difference with a small vertex "
                         "difference means the output drifted in directions that barely move the body")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    body = SMPLBody(a.smpl, device=a.device)
    dev, f64 = body.device, body.dtype
    inp = np.load(a.input, allow_pickle=True)[a.key].item()
    k = a.frame
    T = lambda arr: torch.as_tensor(np.asarray(arr), device=dev, dtype=f64)
    th1 = T(inp["body_pose"][k:k + 1])
    be = T(inp["betas"][k:k + 1])
    starts = {"input k-1": T(inp["body_pose"][k - 1:k])}
    if a.output:
        out = np.load(a.output, allow_pickle=True)[a.key].item()
        starts["output k-1"] = T(out["body_pose"][k - 1:k])
        starts["output k (result)"] = T(out["body_pose"][k:k + 1])
    if a.drift:
        out = np.load(a.output, allow_pickle=True)[a.key].item()
        with torch.no_grad():
            print(f"{'frame':>5s} {'vertex mm':>9s} {'|dθ| rad':>9s} {'max rad':>8s}  largest joints (index: rad)")
            for f in range(a.drift):
                ti, to = T(inp["body_pose"][f:f + 1]), T(out["body_pose"][f:f + 1])
                b = T(inp["betas"][f:f + 1])
                dv = 1000 * (body.vertices(to, b) - body.vertices(ti, b)).norm(dim=-1).mean().item()
                dj = (to - ti).reshape(23, 3).norm(dim=-1)
                top = torch.argsort(dj, descending=True)[:3]
                print(f"{f:5d} {dv:9.1f} {(to - ti).norm().item():9.3f} {(to - ti).abs().max().item():8.3f}  "
                      + ", ".join(f"{int(j) + 1}: {dj[j].item():.2f}" for j in top))
        return
    fields = {"net smoothed": make_field("smooth:" + a.field, device=a.device),
              "net raw": make_field(a.field, device=a.device),
              "smooth_target": make_field("smooth_target")}

    with torch.no_grad():
        v1 = body.vertices(th1, be)
        print(f"{a.key} frame {k}: target has {int(body.count_collisions(v1)[0])} colliding vertices")
        for sname, th0 in starts.items():
            d0 = 1000 * (body.vertices(th0, be) - v1).norm(dim=-1).mean().item()
            c0 = int(body.count_collisions(body.vertices(th0, be))[0])
            dth = (th0 - th1).reshape(23, 3).norm(dim=-1)
            print(f"\nstart '{sname}': {d0:.1f} mm from the target, {c0} colliding vertices, "
                  f"|Θ0-Θ1| {(th0 - th1).norm().item():.3f} rad (largest joint {int(dth.argmax()) + 1}: {dth.max().item():.2f})")
            if sname.endswith("(result)"):
                continue
            for proj, cd, dmp in [(p, c, d) for p, c in (("contact 5 cm", 0.05), ("plain J+", 0.0))
                                  for d in a.damping]:
                for fname, f in fields.items():
                    g = torch.Generator(device=dev).manual_seed(0)
                    sample = body.sample_surface(1000, generator=g)
                    ode = CLOAFODE(body, f, th1, sample, be, None, contact_dist=cd, damping=dmp,
                                   damp_target=a.damp_target)
                    ts = torch.linspace(0, 1, a.steps + 1, device=dev, dtype=f64)
                    traj = odeint(ode, th0, ts, method="rk4", options=dict(step_size=1.0 / a.steps))
                    d = [1000 * (body.vertices(traj[i], be) - v1).norm(dim=-1).mean().item()
                         for i in range(len(ts))]
                    jump = (traj[1:] - traj[:-1]).abs().amax(dim=(1, 2)).max().item()
                    c = int(body.count_collisions(body.vertices(traj[-1], be))[0])
                    ok = "" if torch.isfinite(traj).all() else "  NON-FINITE"
                    dthe = (traj[-1] - th1).norm().item()
                    print(f"  {proj:12s} λ {dmp:<6.0e} {fname:13s} |Θ-Θ1| {dthe:5.2f} rad, end {d[-1]:7.1f} mm, coll. {c:4d}, "
                          f"max step {jump:.3f} rad, proj.err {100 * np.mean(ode.proj_err):5.1f} %{ok}"
                          f"   path: " + " ".join(f"{x:.0f}" for x in d), flush=True)


if __name__ == "__main__":
    main()
