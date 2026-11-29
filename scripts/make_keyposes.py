"""
Key poses for the Keyposes start strategy (Sec. 4.5, Table 4): K-means (K = 128) on the 3D joint
positions of the AMASS training poses; each key pose is the real pose closest to its cluster
centre that is collision-free (no colliding vertex with the mean shape).

  python scripts/make_keyposes.py --smpl data/body_models/smpl --amass data/amass_smpl_30fps.npz \
      --out data/keyposes_128.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloaf.body import SMPLBody  # noqa: E402
from cloaf.integrate import pose_joints  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--amass", required=True)
    ap.add_argument("--out", default="data/keyposes_128.npz")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    body = SMPLBody(a.smpl, device=a.device)
    poses = torch.as_tensor(np.load(a.amass)["body_pose"], device=body.device, dtype=body.dtype)
    with torch.no_grad():
        X = torch.cat([pose_joints(body, p).flatten(1) for p in poses.split(2048)])     # (N,72)
    X = X - X[:, :3].repeat(1, 24)                                                         # pelvis at 0
    print(f"{len(X)} poses", flush=True)

    # k-means++ initialisation, then Lloyd iterations
    C = X[torch.randint(len(X), (1,))]
    for _ in range(a.K - 1):
        d = torch.cdist(X, C).min(-1).values ** 2
        C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1)]])
    for it in range(a.iters):
        lab = torch.cdist(X, C).argmin(-1)
        C = torch.stack([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(a.K)])
    lab = torch.cdist(X, C).argmin(-1)
    inertia = (X - C[lab]).norm(dim=-1).mean().item()
    print(f"k-means: mean joint-vector distance to the centre {inertia * 100:.1f} cm", flush=True)

    keys, sizes = [], []
    for k in range(a.K):
        idx = (lab == k).nonzero().squeeze(-1)
        if not len(idx):
            continue
        order = idx[(X[idx] - C[k]).norm(dim=-1).argsort()]
        for i in order[:50].tolist():                     # closest collision-free member
            with torch.no_grad():
                if body.count_collisions(body.vertices(poses[i:i + 1]))[0] == 0:
                    keys.append(poses[i]); sizes.append(len(idx))
                    break
    keys = torch.stack(keys).cpu().numpy()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, keyposes=keys, cluster_size=np.array(sizes))
    print(f"saved {a.out}: {len(keys)} collision-free key poses")


if __name__ == "__main__":
    main()
