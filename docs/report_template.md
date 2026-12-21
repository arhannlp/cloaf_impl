# CLOAF re-implementation: first results

*Date:*  ·  *Repo:* https://github.com/arhannlp/cloaf_impl (commit: )

## 1. What was done

- Re-implemented CLOAF (Davydov et al., CVPR 2024) from the paper; the official code was not available.
- Components: SMPL Jacobian and pseudo-inverse (Eq. 3–5), motion field network (Eq. 8), ODE integration (Eq. 6), training with the trajectory loss (Eq. 9), self-intersection detection (generalized winding number), sequence correction (successive frames, Sec. 4.2).
- Extension started: correcting all frames vs only colliding frames.

## 2. Check against the paper: Jacobian linearity (Fig. 5, Fig. B.7/B.8)

| ‖δΘ‖ (S = 6890) | RE paper | RE ours |
|---|---|---|
| 1e-6 | ≲ 1e-5 | 2.6e-6 |
| 1e-4 | ≲ 1e-3 | 5.7e-4 |
| 1e-2 | ≈ 7.1e-2 | 2.5e-2 |
| 1e-1 | ≈ 7.0e-1 | 2.8e-1 |

‖f‖ grows linearly with ‖δΘ‖ (slope 1) from 1e-9 to 1e-2, as in Fig. B.7; linearity breaks down above ≈ 3e-2.
Our RE is about 3x lower than the paper's. Θ0 was sampled as 0.2·N(0, I) around the rest pose (the paper does not say how it samples Θ0), where SMPL is more linear; re-run with AMASS poses (`--amass`) to compare.

| S (‖δΘ‖ = 1e-2) | RE paper | RE ours | Time paper (ms, A100) | Time ours (ms, T4) |
|---|---|---|---|---|
| 10 | ≈ 0.7 | 0.81 | ~15 | 48 |
| 30 | | 0.11 | | 47 |
| 100 | ≈ 0.05–0.08 | 0.076 | ~15 | 47 |
| 300 | | 0.036 | | 47 |
| 1000 | < 0.1 | 0.033 | ~20 | 48 |
| 6890 | < 0.1 | 0.053 | ~320 | 48 |

The accuracy trend matches: few points give a poor estimate, S ≥ 100 is accurate, S = 1000 is a good choice.
Our time does not grow with S because we compute the Jacobian with central finite differences: every evaluation runs the full SMPL mesh, so the cost is independent of S. The paper's time grows with S, which suggests a per-output (reverse-mode) Jacobian.

### Real SMPL sanity checks (tests/check_smpl.py)

- All three models load (6890 vertices, 13776 faces); the mesh is watertight.
- The SMPL template already self-intersects in the rest pose at 41 vertices (33 inner thigh / crotch, 8 feet; winding number ≈ 1.45, so not a numerical artefact). This matches the paper's remark that the crotch is prone to natural self-intersections. These vertices are ignored when counting collisions.
- Fully bent elbows: 228 colliding vertices, so real collisions are detected.

### Simple target fields without training (Sec. 4.4, Fig. 3/4, Supp. C)

`scripts/fig_target_field.py`: the Supp. C field (F = 1e-3, r_in = 10 mm, r_out = 30 mm) pulls the left hand towards a target 45 cm above and 15 cm in front of it, starting from the rest pose (T = 1000, RK4 with 200 steps, S = 1000).

![Fig. 3/4](figures/fig34_target_field.png)

| | hand-target distance (start → end) | max colliding vertices |
|---|---|---|
| no obstacle | 47.4 → 8.1 cm | 0 |
| box obstacle (field = 0 inside the box) | 47.4 → 28.9 cm | 0 |

- Without an obstacle the hand reaches the target (the distance is measured to the centre of the wrist+hand region, so it does not go to 0). The rest of the arm and the torso follow only through the least-squares projection J^†; the torso leans slightly towards the target.
- With the box the hand stops at the box: points cannot enter the region where the field is zero.
- No self-intersection in either run.

## 3. Collision detection on clean motion

The paper does not say how self-intersections are counted. On 200 random clean AMASS (ACCAD) frames:

| Test | @0 | @10 | @20 | @50 | @100 | Mean colliding vertices |
|---|---|---|---|---|---|---|
| Full mesh (vertex inside the body), rest-pose vertices ignored | 100 % | 93.5 % | 90.5 % | 80.5 % | 66.0 % | 149.8 |
| Full mesh, + crotch/armpit ignored | 100 % | 93.0 % | 87.5 % | 70.5 % | 32.5 % | 96.4 |
| Non-adjacent parts only, rest-pose vertices ignored | 38.5 % | 19.5 % | 14.5 % | 8.0 % | 4.5 % | 22.5 |
| **Non-adjacent parts only, + crotch/armpit ignored (used)** | **30.0 %** | **15.0 %** | **14.5 %** | **7.5 %** | **4.5 %** | **21.2** |

- Counting every vertex inside the body flags every clean frame: adjacent parts (upper arm against torso, forearm against upper arm) always overlap slightly in SMPL. We therefore count only vertices inside a non-adjacent body part, as SMPLify-X / TUCH do.
- The remaining hits on clean mocap are mostly hands (r_hand 2054, l_hand 1519 vertices over 200 frames): hands resting on the body. AMASS finger poses are dropped when converting SMPL+H to SMPL, so the hands are flat and sink slightly into the surface they touch.
- Col@0 is therefore very sensitive to light contact: 30 % on clean mocap, the same order as the paper's 39.2 % for HMR2.0 on 3DPW. Deep penetrations (Col@100) are rare on clean mocap (4.5 %).
- For sequence correction we treat a frame as colliding only with more than 50 colliding vertices (`collision_min`): this flags 7.5 % of clean frames instead of 30 %, while the injected collisions reach 500+ vertices.

## 3b. HMR2.0 on 3DPW-test (Table 1 / Table 2, HMR2.0 row)

HMR2.0 (official checkpoint) on every person and every valid frame of 3DPW-test (35,515 frames, 37 tracks); boxes from the 3DPW 2D keypoints; ground truth in the camera frame; 14 LSP joints (4D-Humans regressor).

|  | MPJPE | P-MPJPE | Accel | Col@0 | Col@100 |
|---|---|---|---|---|---|
| ours | 80.9 | 53.9 | 16.8 | 48.1 % | 23.2 % |
| paper | 82.0 | 52.7 | 16.1 | 39.2 % | 21.6 % |

![Col.Rate@C](figures/col_curve_hmr2_3dpw.png)

- Accuracy and smoothness match within ~1 mm; small differences are expected from the crops (HMR2.0's own evaluation uses preprocessed crops).
- Our collision test agrees with the paper for larger intersections (Col@100). At C = 0 it is more sensitive because it also counts very shallow contacts of a few vertices; ignoring contacts below 8 vertices gives 39.0 %, the paper's value.
- Typical case (downtown_arguing_00): the hand hanging at the side sinks into the thigh/hip (`l_hand in l_thigh`, ~70 vertices per frame).

## 3c. CLOAF on 3DPW (Table 2): trained network vs training-free field

### Quick check: one sequence (downtown_arguing_00, 2 people, first 100 frames each = 200 frames)

`paper`: Θ0 = previous output, every frame corrected, plain J^† projection. `ours`: our pipeline (contact-constrained projection, only frames with more than 50 colliding vertices are corrected, return phase, temporal smoothing). Network: checkpoint after 25.5k iterations (Sec. 4). The sequence is hard: HMR2.0 collides in 81 % of its frames (39 % on the whole test set at C = 8).

| Field | Mode | MPJPE | P-MPJPE | Accel | Col@0 | Col@8 | Col@100 |
|---|---|---|---|---|---|---|---|
| HMR2.0 (input) | – | 70.2 | 40.7 | 7.3 | 81.0 % | 78.0 % | 57.5 % |
| smooth_target | paper | 70.5 | 40.6 | 11.3 | 80.0 % | | 23.5 % |
| **smooth_target** | **ours** | **70.8** | **42.3** | **6.4** | **48.0 %** | | **0.0 %** |
| network, 19.5k it. (gaps ≤ 4) | paper | 345.4 | | | | | |
| network, 25.5k it. (gaps ≤ 30) | paper | 165.5 | 130.4 | 116.7 | 95.5 % | | 6.5 % |
| network, 25.5k it., start check at C = 8 | paper | 160.4 | 119.9 | 78.3 | 99.0 % | 92.5 % | 8.5 % |
| network, 25.5k it. | ours | 333.9 | 260.4 | 105.2 | 30.5 % | 22.0 % | 6.5 % |
| paper, CLOAF (whole test set) | | 82.3 | 53.2 | 9.4 | 0.0 % | | |

- **Training-free field, our pipeline:** large intersections disappear (Col@100 57.5 → 0 %), accuracy is unchanged (+0.6 mm MPJPE) and the motion is smoother than the input (Accel 7.3 → 6.4).
- **Training-free field, paper protocol:** large intersections drop (57.5 → 23.5 %) but do not vanish, and the motion gets jerkier (Accel 11.3): the J^† projection loses the non-intersection guarantee (Sec. 5b), so outputs keep colliding and later frames cannot start from them.
- **Trained network:** the poses are far from the targets in every setting (MPJPE 160–334 mm).
- In the paper protocol only 2–12 of 100 frames could start from the previous output: almost every output collides (92.5 % even at C = 8, i.e. not shallow contacts), so the start falls back to an older collision-free output, a jittered pose or the rest pose. Raising the threshold of this check from 0 to 8 vertices changed little.

### Why the network fails: free integration on AMASS (`scripts/rollout_test.py`)

Our first implementation of the training loss (Eq. 9) evaluates the network on the straight path between Θ0 and Θ1 (teacher forcing, our simplification; Eq. 9 compares the field's own integrated trajectory Θ_{0→t} with the straight path); on 3DPW it is integrated freely. Here the network is integrated as on 3DPW (RK4, 10 steps) on 8 AMASS training pairs; mean vertex distance to the target pose after the integration (mm):

| Start Θ0 | Shape | Before | Network | smooth_target | point_target |
|---|---|---|---|---|---|
| 4 frames before Θ1 | mean | 35.2 | 27.6 | 1.5 | 1.3 |
| 30 frames before Θ1 | mean | 111.6 | 72.1 | 5.2 | 4.3 |
| rest pose | mean | 300.1 | 178.1 | 14.7 | 12.1 |
| 4 frames before Θ1 | random (σ = 1) | 36.1 | 32.8 | 1.6 | 1.4 |
| 30 frames before Θ1 | random (σ = 1) | 114.4 | 74.4 | 5.4 | 4.4 |
| rest pose | random (σ = 1) | 306.2 | 186.4 | 14.9 | 12.4 |

- The network covers only ~20 % (4 frames) to ~40 % (30 frames, rest pose) of the way, on its own training data; the training-free fields reach the target within a few mm.
- Body shape is not the cause (similar with mean and random shapes), and neither is only the far start (it fails at 4 frames too).
- This agrees with the training loss: 0.23x of a zero field at 25.5k iterations, against 0.06x for the point target (Sec. 4). The network is under-trained; the loss values alone made this look less severe than it is.

### Diagnosis on 64 fixed training pairs (overfit test, pairs up to 30 frames apart)

A fresh network trained only on 64 pose pairs (`cloaf.train --fixed_pairs 64`, 45 min, ~2000 iterations, lr 1e-4), then integrated on 16 of these pairs (`rollout_test.py --fixed_pairs 64`); mean vertex distance to the target, before: 106.8 mm.

| Training | Loss vs zero field | RK4 | Euler (training time points) | smooth_target / point_target |
|---|---|---|---|---|
| straight path (teacher forcing, as in the main run) | 0.055x | 54.0 mm | 50.9 mm | 5.3 / 4.5 mm |
| own integrated pose, input gradient kept | diverged to NaN after ~150 it. | – | – | |
| own integrated pose, inputs detached | 0.45–1.2x, unstable | 76.1 mm | | |

- Even on its own training pairs, the network covers only half of the way, although its training loss is below that of the point-target field.
- Not the time points: Euler at exactly the training time points gives the same result as RK4.
- The loss does not force the end point strongly: it averages the deviation from the straight path in Θ over 10 time points, and the final position is one of them. A network can therefore have a low loss and still stop half way. (The point-target field has a similar loss for the opposite reason: it moves straight in point space, away from the straight path in Θ in the middle, but ends at the target.)
- Training on the network's own states (as the network is used) did not help in this simple form.

**Cause found: the teacher-forced loss does not measure what happens in use** (`rollout_test.py --tf_check`, notebook 5e/5f). The field is run with the training's Euler steps, once on the straight path (as the loss sees it) and once on its own pose (as in use); same 16 pairs, start 106.8 mm from the target.

| Field / training | Loss (Eq. 9, teacher forcing) | end, on straight path | end, own pose (use) | RK4, own pose |
|---|---|---|---|---|
| main checkpoint (all data, 25.5k it.) | 0.141x | 50.0 mm | 64.8 mm | |
| overfit, low pose frequencies + pose direction, Eq. 9, 1.8k it. | 0.045x | 29.7 mm | 59.1 mm | |
| smooth_target / point_target (no training) | 0.315x / 0.311x | 43.6 / 42.6 mm | 3.9 / 3.3 mm | 5.3 / 4.5 mm |
| **overfit, velocity loss, 10.8k it. (20 min)** | 0.015x | 16.6 mm | 21.2 mm | |
| **overfit, velocity loss, 21.5k it. (40 min)** | 0.010x | 12.4 mm | **13.4 mm** | **16.4 mm** |

- The network scores 7x better than the ideal training-free fields on the training loss and still stops far from the target in use. With teacher forcing, the network's inputs never depend on its own outputs, so it learns a fixed sequence of steps for each pair (open loop) instead of a field that corrects deviations (closed loop); the training-free fields do the opposite. Lower loss therefore does not mean a better field, and longer training or a wider network cannot fix this.
- Fourier frequencies were tested first and ruled out as the main cause: with low pose frequencies the network is as sensitive to pose changes as before (`--sensitivity`: 17.4 vs 18.4 % change of the pose velocity for 0.001 rad).
- The teacher forcing was our simplification of Eq. 9, not the paper's method: Eq. 9 integrates the field from Θ0 and compares its own trajectory Θ_{0→t} with the straight path, i.e. it is already closed loop. Our faithful version (`--own_state`) diverged with the full gradient and was unstable with detached inputs (table above).
- **Fix (`--loss velocity`, not in the paper):** every state is supervised on its own. At a random time on the path, moved off it by Gaussian pose noise (≤ 0.05 rad), the field must give the velocity that leads straight from the current pose to Θ1 in the remaining time, v* = J(Θ)(Θ1 − Θ)/(1 − t). Its minimiser follows the straight path in Θ from any state, which is also the optimum of Eq. 9. It is ~10x cheaper per iteration (one Jacobian instead of ten).
- With the same architecture, pairs and time, the distance left in use falls from 59 to 21 mm, then 13 mm after 40 min, still falling. On its own pose the network is now as good as on the straight path (closed loop). From the rest pose (far outside the 64 training pairs) it covers about half of the way (307 → 170 mm; before: 361 mm, worse than not moving).
- **All data (ACCAD), velocity loss, 65.6k iterations (~3 h on a T4, lr 3e-4, mean shape only):** `rollout_test.py --pairs 16`, RK4 10 steps, mean vertex distance to the target (mm):

| Start | betas std | before | network | smooth_target | point_target |
|---|---|---|---|---|---|
| 4 frames apart | 0 | 72.8 | 11.4 | 3.5 | 2.8 |
| 30 frames apart | 0 | 131.2 | 31.7 | 7.1 | 5.1 |
| rest pose | 0 | 307.3 | 51.2 | 15.7 | 12.2 |
| 4 frames apart | 1 | 73.6 | 23.5 | 3.4 | 2.8 |
| 30 frames apart | 1 | 130.9 | 49.4 | 7.2 | 5.1 |
| rest pose | 1 | 304.1 | 114.2 | 15.6 | 12.1 |

  The network now covers 76–84 % of the way with the mean shape (Eq. 9 network: 20–40 %, and worse than not moving from the rest pose), but leaves 3–4x more than the training-free fields. With random shapes (as predicted by HMR2.0) it leaves about twice as much: it was trained on the mean shape only. Next: training with random shapes (`--betas_std 1`) and a lower learning rate (the loss flattened at ~0.043 with lr 3e-4); then the network rows of Table 2.
- **+65.4k iterations with random shapes (`--betas_std 1`, lr 1e-4, 2 h; 131k in total):** network 8.9 / 21.1 / 39.1 mm (mean shape) and 11.4 / 23.2 / 44.3 mm (random shapes) for the starts 4 / 30 frames apart / rest pose. Random shapes are now almost as good as the mean shape (before: 23.5 / 49.4 / 114.2 mm), and the network covers 84–88 % of the way; the training-free fields still leave 2.5–3x less. The loss stays at 0.042–0.046 from ~85k iterations on.
- **3DPW quick check (downtown_arguing_00, 2 × 100 frames) with this network:** paper protocol MPJPE 100.8, Col@100 89.0 % (input 57.5 %): the network *adds* intersections. Spatially smoothed with the kernel of `smooth_target` (`SmoothedField`, σ = 3 cm; costs only 11.4 → 12.1 mm on AMASS): MPJPE 93.8, Col@100 56.5 %. Ours: person 0 MPJPE 63.8 (better than the input), person 1 445 mm: from frame 5 on the poses jump (acceleration up to 1100 mm/frame²) and stay ~480 mm from the input.
- `scripts/debug_frame.py` on frame 5: from the corrected frame 4 (46 mm from the target, 27 colliding vertices) to the HMR2.0 pose (404 colliding vertices), the network does not approach the target at all (46 → 55 mm), with the contact constraint and with plain J^† alike, while making large pose steps (up to 0.2–0.4 rad per RK4 step) and requesting motion SMPL cannot follow (projection error 54–62 % vs 31 % for `smooth_target`, which reaches 4 mm with plain J^†). From the input of frame 4 (1.6 mm away, colliding as well) it works. The network fails for starts away from a deeply self-intersecting target: such targets never occur in the clean mocap training pairs. Frame by frame (each correction starts from the previous one) the drift grows until the poses break. Next: training with noisy targets (`--target_noise`).
- **Noisy targets did not help** (+33k iterations, `--target_noise 0.15`): the network still does not approach the target from the corrected frame 4 (46 → 61 mm with the contact constraint, 50 mm with plain J^†), and on 3DPW both people now break (ours: MPJPE 392 / 422 mm). The unseen-target explanation is therefore unlikely. Next hypothesis: frame by frame, the corrected poses drift in pose-parameter directions that barely move the body (e.g. twists); the network takes Θ(t) and Θ1 as parameters, so it is then far outside its training data, while `smooth_target` only uses point positions (`debug_frame.py --drift`).
- **Cause: the least-squares projection is ill-conditioned** (`debug_frame.py --drift`). Already in frame 0 the corrected pose is 41 mm (vertices) but 2.4 rad (pose parameters) from the input, mostly in the toe (10, 11) and shoulder/hand joints; up to frame 5 the parameter difference grows to 4.0 rad, and in frame 6 the solve returns parameters of ~1e11 rad. With `smooth_target` the outputs drift too (2.1 rad, hand joint 23: 1.36 rad, at 18 mm). The projection solves (J^T J + λI) dΘ = J^T f with λ = 1e-10 × mean diagonal, i.e. practically undamped: joints that move few of the 1000 sampled points (toes, hands) or twists get huge updates from tiny velocity components. `smooth_target` only uses point positions and does not notice; the network takes Θ(t) and Θ1 as inputs and is then far outside its training data. This also explains the failed noisy-target training.
- Fix (our addition): a real damping term, and damping towards the straight pose-space velocity (Θ1 − Θ)/Δt instead of 0 (`--damping`, `--damp_target`): well-constrained directions follow the field, barely constrained ones follow the target pose.
- **Result of the damping** (3DPW quick check, network smoothed, ours, `--damp_target`):

| Damping λ | MPJPE (person 0 / 1) | P-MPJPE | Accel | Col@0 | Col@8 | Col@100 | parameter drift, person 1 (frames 0–14) |
|---|---|---|---|---|---|---|---|
| HMR2.0 input | 70.2 | 40.7 | 7.3 | 81.0 % | 78.0 % | 57.5 % | – |
| smooth_target, λ 1e-10 | 70.8 | 42.3 | 6.4 | 48.0 % | | 0.0 % | 2.0–2.1 rad |
| network, λ 1e-10 | 254.4 (63.8 / 445.0) | 183.6 | 72.0 | 38.0 % | 35.0 % | 1.0 % | 2.4 → 1e12 rad |
| network, λ 1e-4 | 128.8 (60.3 / 197.3) | 84.9 | 129.8 | 48.5 % | 44.0 % | 2.0 % | |
| network, λ 1e-3 | 76.3 (61.0 / 91.5) | 46.6 | 7.3 | 25.5 % | 21.0 % | 0.0 % | 1.2 → 1.7 rad |
| **network, λ 1e-2** | **71.0 (61.2 / 80.8)** | **41.8** | **6.4** | **28.0 %** | **24.0 %** | **0.0 %** | **0.45–0.49 rad, stable** |

  With λ = 1e-2 the trained network is as accurate and smooth as the input and the training-free field, removes all large intersections and leaves fewer colliding frames than `smooth_target` (Col@0 28 vs 48 %). Paper protocol with λ = 1e-4: MPJPE 78.3, Accel 8.7, Col@100 70.0 % (no break-down any more, but no reduction of intersections either). - **Ablation, no field (`--field zero`, λ = 1e-2, ours):** MPJPE 121.3, P-MPJPE 92.1, Accel 6.7, Col@0 22.0 %, Col@8 9.5 %, Col@100 0.0 %. Without the field the corrected frames hardly move from their collision-free start (only the weakly constrained joints follow the damping prior), so they collide even less but are 50 mm less accurate. The network is what brings the poses to the target (121.3 → 71.0 mm); keeping them free of intersections is mostly the work of the contact constraint and the colliding-only start rule of our pipeline.
- **Paper protocol, network, λ = 1e-2:** MPJPE 69.6, P-MPJPE 40.3, Accel 7.6, Col@0 80.5 %, Col@8 74.5 %, Col@100 30.0 % (`smooth_target`: 70.5 / 40.6 / 11.3 / 80.0 % / – / 23.5 %). The trained network now behaves like the training-free field in the paper's protocol: accurate and smooth, large intersections roughly halved, but far from the paper's 0 % (the plain J^† projection, Sec. 5b).

**Decision:** Table 2 and 4 are reported with the training-free field `smooth_target`, which depends on position only (the condition of the non-intersection argument) and needs no training. The network results above are reported as the outcome of the training attempt.

### Table 2 / Table 4 with `smooth_target` (first 150 frames of every track, ~5,500 frames)

A run over all 35,515 frames would take 20–30 h on a T4, so every track is cut to its first 150 frames; HMR2.0 is evaluated on the same frames.

These frames are somewhat easier and collide more often than the whole test set (HMR2.0: 72.6 vs 80.9 mm MPJPE, Col@8 48.0 vs ~39 %), so the CLOAF rows are compared with the HMR2.0 row on the same frames. Runtime of `ours` on a T4: 2.2 h (1.4 s per frame).

- **ours:** large intersections are removed almost completely (Col@100 29.6 → 0.2 %, 10 of 5,550 frames), Col@8 is halved (48.0 → 23.8 %), accuracy is unchanged (MPJPE +0.3 mm, P-MPJPE +0.5 mm) and the motion is slightly smoother (Accel 13.6 → 12.4). The paper reports +0.3 mm MPJPE for CLOAF as well.
- **paper protocol (plain J^†, every frame, Θ0 = previous output):** almost no effect. Col@100 drops only from 29.6 to 20.2 %, Col@0/Col@8 stay at the HMR2.0 level (55.6 / 46.3 %), MPJPE and Accel are unchanged. The previous output could be used as start in only 53 % of the frames (2,951 of 5,550); otherwise it collided and the start fell back to an older collision-free output, a jittered pose or the rest pose (8 %). Runtime 4.8 h on a T4. With the field depending on position only, the flow itself cannot create intersections; they come back in the least-squares projection onto SMPL (Sec. 5b), and the contact constraint of `ours` is what removes them.
- The remaining Col@0/Col@8 frames of `ours` are mostly shallow contacts: frames with at most 50 colliding vertices are left unchanged by design (`colliding_only`), since correcting them changed the poses and made the motion jerkier.

| Method | MPJPE | P-MPJPE | Accel | Col@0 | Col@8 | Col@100 |
|---|---|---|---|---|---|---|
| HMR2.0 (same frames) | 72.6 | 47.2 | 13.6 | 56.1 % | 48.0 % | 29.6 % |
| **CLOAF smooth_target, ours** | **72.9** | **47.7** | **12.4** | **35.2 %** | **23.8 %** | **0.2 %** |
| CLOAF smooth_target, paper (successive) | 72.6 | 47.1 | 13.8 | 55.6 % | 46.3 % | 20.2 % |
| CLOAF smooth_target, paper (jitter) | | | | | | |
| CLOAF smooth_target, paper (keyposes) | | | | | | |
| paper: HMR2.0 / CLOAF successive / jitter / keyposes | 82.0 / 82.3 / 81.6 / 82.9 | 52.7 / 53.2 / 52.6 / 53.6 | 16.1 / 9.4 / 15.9 / 16.4 | 39.2 % / 0 % | | 21.6 % / – |

## 4. Training

- Data: AMASS ACCAD, ~48k frames at 30 fps; test sequences from SFU (not used for training)
- Hardware: Colab T4 GPU. float32 with forward-mode AD for the Jacobian (the paper uses float64; on a T4 float64 was 5x slower: 6.6 vs 1.34 s/iteration)
- Settings the paper does not give, chosen here: hidden width 256, LeakyReLU, per-point network, batch 16, M = 10 Euler steps, frame gap 1–4
- Learning rate: 1e-4 for iterations 0–2000, 3e-4 for 2000–4000 (loss first rose, then fell below the earlier level), then back to 1e-4
- Loss curve: (insert plot)

Loss compared with two reference fields on the same pose pairs (`scripts/loss_reference.py`):

| Field | Loss after 2000 iterations | vs zero field |
|---|---|---|
| Zero field (body does not move) | 9.9e-4 | 1.00x |
| Network, 2000 iterations | 5.5e-4 | 0.56x |
| **Network, 4000 iterations** | **4.9e-4** | **0.50x** |
| Point target (each point straight to its target) | 5.9e-5 | 0.06x |
| Network, 14k iterations | | 0.26x |
| Network, 19.5k iterations | | 0.20x |
| Network, 25.5k iterations | 2.26e-4 | 0.23x |

Continued training: 25.5k iterations in total, learning rate later lowered to 3e-5 (the loss fluctuated at 1e-4); from 19.5k iterations, pose pairs up to 30 frames apart (on 3DPW the flow often starts far from the target). On pairs up to 30 frames apart, the network reaches 0.15x of a zero field (8.0e-3) and is better than the point target there (0.25x), but integrated freely it still does not reach its targets (Sec. 3c).

## 5. Results on motion sequences with injected self-intersections

Collisions were injected by smoothly rotating one shoulder into the torso over 30 frames (frames 30–59) of clean AMASS motion, so the clean motion is known. Test sequence: SFU `0005_2FeetJump001` (held out from training), 90 frames at 30 fps, injection +1.2 rad on `body_pose[50]` (295 colliding vertices at the peak frame). A frame counts as colliding with more than 50 colliding vertices. Solver: RK4, 10 steps. Network after 4000 iterations.

| Field | Mode | Colliding frames before → after | Colliding vertices (sum) before → after | Dist. to clean motion (mm) input → CLOAF | Max jerk (mm) input → CLOAF | s/frame |
|---|---|---|---|---|---|---|
| Network | all | 49 → 14 | 15811 → 6914 | 14.9 → 524.3 | 18.1 → 1998.6 | 2.57 |
| Network | colliding_only | 49 → 38 | 15811 → 21712 | 14.9 → 207.4 | 18.1 → 2451.1 | 1.51 |
| smooth_target (σ = 3 cm) | all | 49 → 46 | 15811 → 16249 | 14.9 → 15.8 | 18.1 → 18.0 | 2.60 |
| point_target (Supp. C) | all | 49 → 48 | 15811 → 16169 | 14.9 → 16.0 | 18.1 → 17.7 | 2.59 |

Start poses used (network, all): previous frame 75, last collision-free pose 11, skipped 4 (frames 0–3 already collide in the clean motion and no collision-free start was found).

### What the numbers say

1. **The network removes collisions only by destroying the pose.** In `all` mode the colliding frames drop from 49 to 14, but the body moves on average half a metre away from the clean motion and jumps by up to 2 m between frames. This is not a correction.
   Likely causes: (a) the network is under-trained (loss 0.50x of a zero field vs 0.06x for the point-target reference); (b) the test situations are outside the training distribution: training pairs are at most 4 frames apart and clean, while here the start pose can be the last collision-free frame many frames back and the target has a shoulder bent by 1.2 rad; (c) with successive frames, every error is carried into the next frame.
2. **The training-free fields do not remove collisions.** They move the body by only a few millimetres: each point is driven to its position in the target pose, so the integration ends at the colliding target. The non-intersection argument holds for points that move freely; after the least-squares projection onto SMPL (J^†) the torso cannot "dent" where the arm pushes, and the arm ends up inside it anyway. The same effect appeared in the simple target-field test (Sec. 2: 0 → 7 colliding vertices).
3. **The clean motion itself collides.** 19 frames outside the injected window exceed 50 colliding vertices (hands close to the body during the jump), and the first 4 frames have no collision-free start pose. This sequence is harder than expected as a test case.

## 5b. Where the guarantee breaks: free flow vs projected flow

`scripts/free_flow_test.py` integrates the same field twice from the last collision-free frame (29, 10 colliding vertices) towards three colliding frames of the same sequence: once with all 6890 vertices moving freely (no SMPL, as in Eq. 1), once projected onto SMPL with J^+ (Eq. 6). RK4, 20 steps.

| Field | Target frame | Colliding vertices in target | Free flow: at end (dist. to target) | Projected flow: at end (dist. to target) | Projection error |
|---|---|---|---|---|---|
| smooth_target (σ = 3 cm) | 35 | 651 | **22** (3.9 mm) | 562 (3.4 mm) | 16.7 % |
| smooth_target | 45 | 296 | **128** (26.0 mm) | 334 (11.5 mm) | 31.1 % |
| smooth_target | 55 | 923 | **20** (6.6 mm) | 918 (5.1 mm) | 17.9 % |
| point_target (control) | 35 / 45 / 55 | 651 / 296 / 923 | 619 / 309 / 927 | 619 / 311 / 928 | 3–12 % |
| network (4000 it.) | 35 / 45 / 55 | 651 / 296 / 923 | 17 / 111 / 33 (113 / 379 / 128 mm) | 0 / 639 / 0 (81 / 359 / 245 mm) | 68–77 % |

Projection error = ||J J^+ f − f|| / ||f||, the share of the requested point motion that SMPL cannot follow.

- **The flow itself works.** With a field that is a function of position (smooth_target), freely moving points avoid 57–98 % of the collisions while staying within a few millimetres of the target: trajectories cannot cross, as Eq. 1 promises. This also confirms that the collision test behaves as intended.
- **The projection onto SMPL undoes it.** Projected with J^+, the same field reaches almost all of the target's collisions. SMPL cannot follow 17–31 % of the requested motion, and what it drops is the shared motion of the few points at the contact: they are a small fraction of the 1000 samples, so the least-squares fit ignores them.
- The control behaves as expected: point_target is not a function of position (each point has its own target), so it keeps the collisions with or without projection.
- The network asks for motions SMPL cannot perform (68–77 % projection error) and does not reach the target even in free flow: it is under-trained, independently of the projection issue.

**Consequence.** The paper's guarantee holds for the free flow; after the projection it is only approximate, and in our tests it is lost. The paper reports 0.0 % collisions, so either its learned field asks only for motions SMPL can follow at contacts, or its collision measure differs; worth asking the authors.

**Extension 1: weighted projection.** Give points near a non-adjacent body part more weight in the least squares, dΘ = (J^T W J)^-1 J^T W f with w = 1 + λ·exp(−d²/2τ²) (d: distance to the nearest point of a non-adjacent part, τ = 2 cm; λ = 0 is the paper). smooth_target field, projected flow, colliding vertices at the end (distance to target):

| λ | Frame 35 (target 651) | Frame 45 (target 296) | Frame 55 (target 923) | Projection error |
|---|---|---|---|---|
| 0 (paper) | 562 (3.4 mm) | 334 (11.5 mm) | 918 (5.1 mm) | 17–31 % |
| 20 | 487 (6.0 mm) | 436 (21.0 mm) | 896 (9.5 mm) | 27–43 % |
| 100 | 385 (10.5 mm) | 431 (31.8 mm) | 787 (15.9 mm) | 44–64 % |
| 500 | 318 (15.8 mm) | 445 (48.7 mm) | 686 (23.7 mm) | 60–109 % |
| free flow (reference) | 22 | 128 | 20 | – |

Weighting helps for two of the three frames (−26 % to −51 %), hurts the third, and stays far from the free flow. The reason is the requested motion itself: in the free flow the torso surface yields where the arm pushes it, and SMPL has no parameter that dents the torso. However strongly the contact points are weighted, SMPL can only follow an average of their request, and the arm still moves into the torso, only more slowly.

**Extension 2: contact constraint.** Instead of re-weighting the request, forbid the part of the motion that causes the collision: for every pair of sample points on non-adjacent parts closer than 5 cm, their distance may not decrease, n^T (J_i − J_j) dΘ ≥ 0 with n the unit vector between them. Violated pairs are enforced with a large penalty in a few active-set iterations (`body.contact_constrained_solve`); sliding along the contact remains allowed, so SMPL can stop the arm at the torso instead of denting it. Checked on a synthetic case (all approaching pairs stopped). Result on the real body (smooth_target, frame 45, RK4 10 steps, CPU):

| Frame 45 (target: 296 colliding vertices) | Colliding at the end | Worst along the path | Distance to target | Projection error |
|---|---|---|---|---|
| Free flow (reference) | 153 | 153 | 26.8 mm | – |
| Projected, J^+ (paper) | 328 | 936 | 11.6 mm | 30.6 % |
| **Projected, contact constraint 5 cm** | **17** | **30** | 115.9 mm | 89.4 % |

The start pose already has 10 colliding vertices, so the constraint creates almost no new collision, along the whole path (38 active constraints on average). It even beats the free flow, where the torso yields to the arm: here the arm is stopped at the contact instead. The price is the distance to the colliding target (116 mm on average over all vertices). Some distance is expected, because the target has the arm 1.2 rad inside the torso, but the average suggests that other body parts move as well to satisfy the constraints; the distance to the clean motion and the animations will tell whether this is a good correction.

## 5c. Sequence correction with the contact constraint

Same sequence (SFU `0005_2FeetJump001`), 60 frames, collision injected in frames 20–39 (`body_pose[50]` +1.2 rad, 319 colliding vertices at the peak), smooth_target field, RK4 10 steps. A frame counts as colliding with more than 50 colliding vertices; `colliding_only` keeps the other frames unchanged.

| | Colliding frames | Colliding vertices (sum) | **Distance to the clean motion** | Jerk mean / max | Shift of clean frames | Start pose: previous / fallback / skipped |
|---|---|---|---|---|---|---|
| Input (with injected collision) | 28 / 60 | 12108 | 15.2 mm | 5.0 / 17.3 mm | – | – |
| No constraint, colliding_only | 26 / 60 | 12190 | 15.0 mm | 5.6 / 20.3 mm | 0 | 5 / 20 / 3 |
| No constraint, all (paper) | 28 / 60 | 12174 | 15.6 mm | 5.3 / 18.5 mm | 1.2 mm | 31 / 25 / 4 |
| **Contact constraint, colliding_only** | **3 / 60** | **2002** | **11.9 mm** | 12.4 / 63.0 mm | **0** | 25 / 0 / 3 |
| **Contact constraint, all** | **5 / 60** | **1702** | 14.2 mm | 12.4 / **31.6 mm** | 8.2 mm | 55 / 1 / 4 |

Time per frame on a T4: 1.3 s (colliding_only, no constraint), 2.7 s (all); 46 s on the Colab CPU. The remaining colliding frames are frames 0–3: the clean motion already collides there and no collision-free start pose exists.

- **Without the constraint, neither mode removes the collisions** (28 → 26–28 frames): the paper's J^+ projection does not help in this test, consistent with Sec. 5b.
- **With the constraint, both modes remove about 85 % of the colliding vertices**, and the chain of successive frames holds: almost every corrected frame starts from the previous output, because the outputs are collision-free. Without the constraint, about half of the frames fall back to an older pose.
- **The corrected motion is closer to the clean motion than the input** in `colliding_only` (11.9 vs 15.2 mm). The 116 mm "distance to target" of the single-frame test (Sec. 5b) was misleading: the target is the wrong pose; what matters is the distance to the clean motion.
- **The trade-off the project asks about is visible**:
  - `colliding_only` preserves the original motion best (closest to the clean motion, clean frames untouched) but has the largest jump (63 mm), presumably at the transitions between corrected and kept frames.
  - `all` halves the largest jump (32 mm) but also moves frames that did not need it (8.2 mm on average) and ends further from the clean motion (14.2 mm).
- **Jitter inside the corrected window**: the mean jerk is 12.4 mm in both modes (5.0 in the input), so the motion is also less smooth inside the window, not only at its borders.

![Per-frame jerk, distance to the clean motion and colliding vertices](figures/jerk_jump_constraint.png)

*Per frame (`scripts/plot_jerk.py`): jerk, distance to the clean motion, colliding vertices. Shaded: injected collision (frames 20–39).*

What the per-frame view shows:

- **Inside the window both constrained modes work**: the input drifts up to 85 mm from the clean motion, the constrained outputs stay at 30–46 mm with almost no colliding vertices. The paper's projection (green) follows the input and keeps the collisions.
- **`colliding_only`: the largest jumps are at the transitions.** The peaks at frames 50 (63 mm) and 55 (42 mm) are in a stretch where the clean motion itself collides (frames 44–54, about 150 vertices) and is therefore corrected. When the correction stops, the output falls back from 30 mm to 0 mm away from the input in a single frame (frame 49): this is the "sudden change between frames" the project description anticipates. The peak at frame 38 is the end of the injected window.
- **`all`: no jump back, but drift.** Every frame starts from the previous output and the flow does not quite reach its target (projection error), so the error accumulates: after the window the output never returns to the input, and the distance to the clean motion grows to 30 mm by the end. Frames before the window are moved as well (3–7 mm).
- **Open question**: the collision in the clean motion at frames 44–54 may be a natural contact rather than an error; with the 50-vertex threshold it is corrected.

**Extension 3: fading the correction out (return phase).** To avoid the jump back in `colliding_only` without the drift of `all`: after a corrected stretch, keep the last correction offset Δ = Θ_out − Θ_in and add it to the following collision-free frames, shrunk by a factor (0.7) every frame, until its effect is below 5 mm (mean vertex distance); if a faded pose collides, that frame is corrected with CLOAF as usual (`--return_eps 0.005`).

| | colliding_only | + return phase | all |
|---|---|---|---|
| Colliding frames | 3 / 60 | 4 / 60 | 5 / 60 |
| Distance to the clean motion | **11.9 mm** | 14.9 mm | 14.2 mm |
| Mean jerk outside / inside the window | 10.3 / 16.2 mm | **6.7** / 17.3 mm | 11.1 / **14.6** mm |
| Largest jerk (frame) | 63.0 (50) | 58.8 (31) | **31.6** (45) |
| Clean frames moved | 0 | 4.0 mm (return phases) | 8.2 mm |

![colliding_only, with return phase, and all](figures/jerk_return_phase.png)

- **The jumps at the transitions are gone**: the peaks at frames 50 and 55 disappear and the mean jerk outside the window drops to 6.7 mm, the lowest of the three.
- **No drift**: after each return phase (7 frames in total) the output is back on the input (frames 42 and 57), unlike `all`.
- **Price**: the correction lasts a few frames longer, so the average distance to the clean motion grows from 11.9 to 14.9 mm.
- **Remaining problem: jitter inside the window.** The largest jump is now at frame 31, in the middle of the injected collision, where the output switches from 60 to 43 mm away from the clean motion in one frame (the plain `colliding_only` run has a similar peak at frame 29). Each frame is corrected independently and the active contact pairs change from frame to frame, so consecutive frames can land on different solutions. Corrected outputs may also keep up to 50 colliding vertices (the threshold), which then become the start of the next frame.

**Extension 4: temporal smoothing.** After the correction, each modified frame is replaced by a Gaussian-weighted average of the output poses around it (σ in frames), unless the average collides; unmodified frames stay as they are (`--smooth_sigma 1.5`).

| | return phase | **+ smoothing σ = 1.5** | + smoothing σ = 3 | all |
|---|---|---|---|---|
| Colliding frames | 4 / 60 | **3 / 60** | 3 / 60 | 5 / 60 |
| Colliding vertices (sum) | 2315 | 1907 | 1646 | 1702 |
| Distance to the clean motion | 14.9 mm | 15.1 mm | 18.3 mm | 14.2 mm |
| Mean jerk inside / outside the window | 17.3 / 6.7 mm | **12.3 / 5.9 mm** | 13.8 / 8.8 mm | 14.6 / 11.1 mm |
| Largest jerk (frame) | 58.8 (31) | 38.2 (38) | 58.4 (22) | 31.6 (45) |
| Frames smoothed | – | 34 of 34 | 34 of 34 | – |

![Return phase with and without temporal smoothing](figures/jerk_smoothing.png)

- **σ = 1.5 removes the jitter inside the window** (the 59 mm peak at frame 31 is gone) and gives the lowest mean jerk both inside and outside the window. Every smoothed pose was collision-free, so all 34 modified frames were smoothed.
- **σ = 3 is too strong**: it averages corrected frames with unmodified neighbours over a wider range, which pulls the poses away from the clean motion (18.3 mm) and creates new jumps where the smoothed stretch meets unmodified frames (frames 22 and 43–45).
- The largest remaining jump (38 mm at frame 38) is at the end of the injected window, where the input itself changes fast (17 mm in the clean motion).
- **The average distance to the clean motion (15.1 mm) is about that of the input** although the collisions are removed. Inside the injected window the correction halves the distance (input up to 85 mm, corrected about 45 mm); the average is raised by the return phases and by the corrected natural contact in frames 44–54, where the clean motion is the reference.

**Chosen setting**: contact constraint 5 cm, `colliding_only`, return phase (5 mm, decay 0.7), smoothing σ = 1.5.

## 5d. The working pipeline on real motion (no injected collision)

`scripts/cloaf_correct.py` with the chosen settings (Sec. 5c, `cloaf/pipeline.py`) on the first 90 frames of SFU `0005_2FeetJump001` as recorded, without any injected collision. T4 GPU.

| | Before | After |
|---|---|---|
| Colliding frames (> 50 vertices) | 31 / 90 | **0 / 90** |
| Colliding vertices (sum) | 5177 | **567** (−89 %) |
| Mean change of the body | – | 13.5 mm |
| Largest jerk | 17.4 mm | 27.9 mm |
| Start poses | – | previous output 31, last collision-free 1, jitter 1, rest pose 2, skipped 0 |
| Return-phase frames / smoothed frames | – | 18 / 51 |
| Time | – | 1.3 s per frame |

![Frame 0: input (hands inside the hips, 730 colliding vertices) and CLOAF output (0)](figures/natural_jump_frame0.png)

- Every colliding frame is corrected, including the first ones, which collide from the start: they now start from the rest pose or a jittered pose instead of being skipped.
- The largest jerk grows only from 17 to 28 mm (63 mm before the return phase and the smoothing).
- **Open question**: these collisions belong to the recorded motion itself: the hands rest on the hips and sink into them, mostly because the finger poses are lost when AMASS (SMPL+H) is converted to SMPL and the hands become flat. CLOAF moves the hands out of the hips. Whether such natural contacts should be corrected depends on the application.

## 6. Observations from the animations

Three 3DPW tracks from the Table 2 runs (first 150 frames, `smooth_target`), compared with `scripts/compare_track.py` (notebook cell V): per-frame colliding vertices, mean vertex distance to the HMR2.0 input and mean vertex acceleration, plus a side-by-side GIF with colliding faces in red. "paper" corrects every frame (plain J^†); "ours" only frames with > 50 colliding vertices (contact constraint, return phase, smoothing).

| Track | Method | changed | Col@0 | Col@8 | Col@100 | dist mm | accel | max accel |
|---|---|---|---|---|---|---|---|---|
| downtown_arguing_00/1 | HMR2.0 | 0 | 87.3 % | 86.7 % | 72.7 % | 0.0 | 9.39 | 47.9 |
| | paper | 150 | 86.7 % | 85.3 % | 41.3 % | 7.5 | 11.15 | 45.1 |
| | ours | 127 | 70.0 % | 64.0 % | 0.0 % | 15.9 | 3.89 | 47.9 |
| downtown_upstairs_00/0 | HMR2.0 | 0 | 71.3 % | 67.3 % | 52.7 % | 0.0 | 14.58 | 102.9 |
| | paper | 150 | 72.0 % | 67.3 % | 34.0 % | 4.3 | 17.12 | 97.9 |
| | ours | 97 | 31.3 % | 25.3 % | 0.0 % | 13.0 | 7.39 | 24.6 |
| office_phoneCall_00/1 | HMR2.0 | 0 | 74.7 % | 67.3 % | 30.7 % | 0.0 | 9.23 | 31.2 |
| | paper | 150 | 72.7 % | 62.7 % | 26.0 % | 2.3 | 10.86 | 36.0 |
| | ours | 73 | 58.7 % | 40.0 % | 0.0 % | 7.8 | 6.09 | 28.2 |

(accel in mm/frame²; dist = mean vertex distance to the input in mm)

- **Paper protocol (every frame) adds jitter.** It changes every frame but only by a few mm, collisions mostly stay, and the mean acceleration is *higher* than the input on all three tracks (+16–19 %). In stretches with persistent collisions the output alternates frame by frame (e.g. upstairs frames 0–30: colliding vertices ~100 / ~10, distance to input ~14 / ~3 mm, acceleration spikes of ~25 vs ~4 in the input). Probable cause: the start pose Θ0 switches between the previous output (when it has ≤ 8 colliding vertices) and an older collision-free output, and the plain J^† projection lands in a different place from each start. This is our implementation of the start rule; the paper does not describe what happens when the previous output collides.
- **Ours removes the large intersections** (Col@100 0 % on all three tracks) and the corrected stretches are smooth. Inside corrected stretches the acceleration falls to ~1–3 mm/frame², below the input (the temporal smoothing also removes HMR2.0's frame-to-frame noise there; over all 5,550 frames Accel error vs ground truth improves 13.6 → 12.4, so this is not over-smoothing on average). The price is a larger deviation from the input: up to 30–50 mm mean vertex distance in deep collisions (upstairs frames 76–90, arguing 80–92), compared with ≤ 15 mm for paper.
- **Residual contacts in ours:** in many corrected stretches 20–40 vertices stay in contact (arguing frames 0–35 and 115–150). The contact constraint stops point pairs closer than 5 cm from approaching further but does not push them apart, so contacts that are deep enough to count as intersections remain. Together with the unchanged frames with ≤ 50 colliding vertices, this explains why Col@0/Col@8 are only partly reduced.
- **Transitions (colliding_only):** no acceleration spikes appear at the boundaries of the corrected stretches that exceed the input's own acceleration; the largest spikes (arguing frame 57, upstairs frame 76) are already in HMR2.0. The distance to the input ramps up and down over 2–5 frames at entry and exit (e.g. upstairs 73–78: 0 → 46 mm, 98–105: 25 → 0 mm), which is visible in the animation as the arm moving away from the body and back. Quantitative comparison with the input at the same frames: `accel@trans` column of `compare_track.py` (to be filled).
- Plots and GIFs: `results/compare/<track>.png|.gif` on Drive (not in the repository).

## 7. Limitations and open questions

- The trained network does not reach its targets when integrated freely (Sec. 3c); Table 2/4 use the training-free field instead. Whether longer training on all of AMASS closes the gap is open.
- The 3DPW tables use the first 150 frames of every track (compute time), not all 35,515 frames.
- Training: about 9 h on a Colab T4 in total (25.5k iterations, ACCAD only) in float32. The paper trained on all of AMASS on an A100 in float64; training length is not reported.
- Training distribution: pose pairs 1–4 frames apart from clean mocap. Correction needs larger gaps and colliding targets; the paper does not say whether it trains on such pairs.
- The non-intersection guarantee is only approximate after projecting the velocities onto SMPL with J^† (least squares); in our tests this is enough to leave the collisions in place.
- The contact constraint stops any further approach of point pairs on non-adjacent parts once they are closer than 5 cm. Existing contacts can stay, slide or separate, but in corrected frames a new contact (e.g. a hand moving onto a knee) stops about 5 cm short. Possible refinement: allow approach in proportion to the remaining gap, approach rate ≤ κ (d − d_min) with d_min ≈ 5 mm, and sample more densely near contacts (1000 samples are ~4 cm apart on the body surface).
- Details the paper does not specify (see README, "Ambiguities"): collision detection, network size and inputs, training settings, crotch/armpit mask, solver tolerances.

## 8. Next steps

1. Train longer and on more data (all of AMASS, ideally on a university GPU), and with larger frame gaps so that the network sees start/target pairs like those met during correction; check whether the loss reaches the point-target level.
2. Contact the authors for code or a checkpoint, to separate implementation issues from training issues.
3. Run HMR2.0 on 3DPW-test; calibrate the collision detector against Table 1 (HMR2.0 Col@0 = 39.2 %).
4. CLOAF on 3DPW: reproduce Table 2 (82.3 / 53.2 / 9.4 / 0.0 %) and Table 4.
5. Extension: `all` vs `colliding_only` on more tracks (Sec. 6); fix the start-pose rule of the paper protocol (jitter) and test a soft fade-in/out at the transitions.
