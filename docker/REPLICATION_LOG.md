---
venue: ICRA
year: 2023
repo: intuitive-robots__ML-Cur
url: https://github.com/intuitive-robots/ML-Cur
commit: 7326173
paper: Curriculum-Based Imitation of Versatile Skills
languages: Python, Jupyter Notebook
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/eval_toy.py, docker/demo_scripts.py, docker/extract_nb_figs.py
base_image: python:3.10-slim
gpu_required: "no"
data: bundled (demo/planar_robot_demo/planar_data.npz; U-GMM data synthesised by the repo)
demo: executes demo_gmm.ipynb and demo_planar.ipynb headless (figures saved), runs the demo modules, then evaluates EM vs ML-Cur (random and k-means init) vs 1-NN/10-NN on the U-GMM and planar-reacher toy tasks over 10 seeds
run_command: "docker build --progress=plain -t osrr/intuitive-robots__ml-cur:demo . && docker run --rm --cpus=3 --name osrr_mlcur -v $PWD/out:/out osrr/intuitive-robots__ml-cur:demo"
result: partial
result_detail: "Both notebooks run and reproduce the paper's Fig. 2 qualitatively; planar reacher, 10 seeds, notebook settings: collision rate EM 0.280 vs ML-Cur 0.045, MDE 2.30 vs 0.50, success 0.10 vs 0.84 (k-means init: ML-Cur 0.007 / 0.083 / 0.993); U-GMM: ML-Cur avoids mode averaging (in-mode rate 0.976 vs EM 0.720 with k-means init, but with random init only 6/10 seeds put both components on true modes); table-tennis and Franka obstacle-avoidance experiments (paper Figs. 3-5, Table I) not replicable: data/simulators not released"
fixes: "none to upstream code; Python >= 3.10 needed (int | float annotations); pinned early-2023 pip versions; MPLBACKEND unset for nbconvert so inline figures are captured; public API hard-codes seed 0, so the evaluation calls ml_cur.distribution.factory with explicit seeds"
image_size: 536 MB
build_minutes: 1
work_minutes: 25
date: "2026-12-07"
---

## Summary

ML-Cur is a small NumPy/SciPy/autograd/nlopt package: EM-like training of a GMM or of a mixture of linear experts with per-component, per-sample curriculum weights. The entropy scale is tuned automatically from a minimum number of effective samples. It has no deep learning and needs no GPU. A `python:3.10-slim` image installs it in about one minute.

The default container does three things:
1. It executes both upstream demo notebooks headless and extracts their figures.
2. It runs the demo data and visualisation modules.
3. It runs an evaluation script I added. Over 10 seeds, this script compares ML-Cur with the repo's EM baselines and with 1-NN/10-NN on the two toy tasks shipped with the repo. It uses the paper's metrics: collision rate and mean distance error (MDE), plus success rate and likelihood.

The figures reproduce the qualitative claims of the paper. In Fig. 2 (planar reacher, 2 components), EM averages modes and crashes into the obstacles, while ML-Cur ignores the smallest mode and reaches the targets. On the U-GMM toy, EM averages two of the three modes and ML-Cur does not. The quantitative evaluation agrees.

The paper's quantitative experiments (table tennis in MuJoCo, real Franka obstacle avoidance: Figs. 3-5, Table I) cannot be run, because their data and environments are not in the repo. Hence **partial**.

## Repository

- `ml_cur/public.py`: `EmGmm`, `MlCurGmm`, `EmLinEmm`, `MlCurLinMoe` (scikit-learn style). The init seed is hard-coded to 0 inside `fit`.
- `ml_cur/learner/`: `em.py` (EM), `ml_cur.py` (static alpha), `ml_cur_dual.py` (alpha per component from H_min = log n_eff via L-BFGS dual, used by the public API).
- `ml_cur/distribution/`: GMM, LinEMM (softmax-gated linear experts, the EM baseline), LinMOE (linear experts with Gaussian context components, ML-Cur), `factory.py` (random / k-means init).
- `demo/`: `demo_gmm.ipynb`, `demo_planar.ipynb`, `u_gmm_demo/` (dataset + 2D visualiser), `planar_robot_demo/` (`planar_data.npz`: 1780 train / 200 test 10-DoF joint configurations with 2D target contexts; forward kinematics and obstacle drawing).
- No tests, no Dockerfile, no table-tennis or Franka data or code, and no MDN/NFlow/EIM baselines.
- In the paper (arXiv 2304.05171), the planar reacher appears only qualitatively (Fig. 2, Fig. 6 ablations). The quantitative results are the table-tennis valid strike rate and MDE (Figs. 3-4, Table I ablations) and the Franka obstacle-avoidance collision rate and MDE (Fig. 5, 12 components, 20 trials, box plots only).

## Steps

1. Read the README, `setup.py`, the public API, the learners and the notebooks. Got the paper PDF from arXiv for the metrics.
2. Wrote the `Dockerfile`: python:3.10-slim (the `int | float` annotations need Python >= 3.10) with numpy 1.24.4, scipy 1.10.1, scikit-learn 1.2.2, autograd 1.5, nlopt 2.7.1, matplotlib 3.7.1, nbconvert 7.2.10 and ipykernel 6.22.0. It sets `OMP/OPENBLAS/MKL_NUM_THREADS=3`. The build worked on the first try (about 1 min).
3. First run. Both notebooks executed, but 0 figures were captured, because `MPLBACKEND=Agg` in the image overrode the inline backend of ipykernel. Fix: `env -u MPLBACKEND jupyter nbconvert ...`. After that, 3 figures per notebook were saved.
4. Wrote `docker/eval_toy.py`. Collision checking uses 25 points per link against the 3 rectangles drawn by `planar_vis.draw_obstacles`. The distance error is from the end effector to the context target. For seeds, I call `factory.build_*` and the learners directly, with the same code path and hyper-parameters as the notebooks.
   With the notebook settings (random init), the first U-GMM run showed ML-Cur to be seed-sensitive: in-mode rate 0.96-0.97 on some seeds and about 0.5 on others. A sweep (`train_iter` 10/30/100, active fraction 0.3/0.4, random vs k-means init, 10 seeds) showed that random init needs about 100 iterations to be reliable. With `init_mode="kmeans"` (a public API option), 10/10 seeds succeed already at 10 iterations. The evaluation therefore reports both inits, for EM and ML-Cur alike.
5. Final run: all steps PASS, 17.6 s wall time (evaluation 8.4 s), host load average about 9.3 (`uptime` 9.33, 9.94, 11.14), `--cpus=3`, CPU only.

## Result

```
[demo] demo_gmm OK (4 s)
[demo]   3 figures saved from demo_gmm_executed
[demo] demo_planar OK (3 s)
[demo]   3 figures saved from demo_planar_executed
[demo] toy-task evaluation, seeds: 0 1 2 3 4 5 6 7 8 9
[eval] U-GMM (2 components, 3 true modes)
[eval]   EM           n=10  test_loglik=-2.913+-0.014  comps_on_true_mode=1.000+-0.000  in_mode_rate=0.721+-0.004
[eval]   ML-Cur       n=10  test_loglik=-4.330+-0.533  comps_on_true_mode=1.300+-0.900  in_mode_rate=0.772+-0.212
[eval]   EM-km        n=10  test_loglik=-2.918+-0.000  comps_on_true_mode=1.000+-0.000  in_mode_rate=0.720+-0.004
[eval]   ML-Cur-km    n=10  test_loglik=-5.267+-0.001  comps_on_true_mode=2.000+-0.000  in_mode_rate=0.976+-0.002
[eval] Planar reacher (2 components, 200 test contexts)
[eval]   test_demos   n= 1  collision_rate=0.000  mde=0.075  success_rate=1.000
[eval]   EM           n=10  collision_rate=0.280+-0.017  mde=2.302+-0.073  success_rate=0.101+-0.019  test_cond_loglik=17.753
[eval]   ML-Cur       n=10  collision_rate=0.045+-0.043  mde=0.499+-0.459  success_rate=0.840+-0.162  test_cond_loglik=-152.1+-55.9
[eval]   EM-km        n=10  collision_rate=0.231+-0.047  mde=1.800+-0.100  success_rate=0.126+-0.019  test_cond_loglik=17.530
[eval]   ML-Cur-km    n=10  collision_rate=0.007+-0.002  mde=0.083+-0.000  success_rate=0.993+-0.002  test_cond_loglik=-223.3+-0.4
[eval]   1-NN         n=10  collision_rate=0.000+-0.000  mde=0.081+-0.000  success_rate=1.000+-0.000
[eval]   10-NN        n=10  collision_rate=0.000+-0.000  mde=0.102+-0.003  success_rate=1.000+-0.000
[eval] init=random: ML-Cur beats EM on U-GMM in-mode rate: True; on planar collision rate and MDE: True
[eval] init=kmeans: ML-Cur beats EM on U-GMM in-mode rate: True; on planar collision rate and MDE: True
[eval] ML-Cur beats EM overall: True
[demo] RESULT: PASS
```

Comparison with the paper:

- Fig. 2 and the notebook figures: the executed notebooks give the same pictures as the paper and the committed notebook outputs.
  - EM baseline: the arm configurations spread over the obstacles, and the end effectors miss the targets.
  - ML-Cur: the configurations follow the upper mode and reach the targets, except a few samples drawn from the second, "ignored" component.
  - U-GMM: the EM ellipses span two modes, while the two ML-Cur ellipses sit on the two upper modes.
- In numbers, at the notebook settings ML-Cur cuts the collision rate from 0.28 to 0.045 and the MDE from 2.3 to 0.5. With k-means init it reaches 0.007 / 0.083, which is close to 1-NN (0 / 0.081).
- The paper's Fig. 5 (Franka task) also shows 1-NN with the lowest collision rate and ML-Cur with the lowest or close MDE. The planar toy, with dense data, shows the same pattern.
- EM has the higher likelihood. This is expected: ML-Cur trades likelihood (mode covering) for mode seeking, which is the point of the paper.
- Outputs:
  - `out/demo_*_executed.ipynb`
  - `out/figs/*.png` (notebook figures and the evaluation trajectories for seed 0)
  - `out/eval_toy.csv` (per-seed rows)

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/intuitive-robots__ML-Cur.git
cd intuitive-robots__ML-Cur
docker build --progress=plain -t osrr/intuitive-robots__ml-cur:demo .
mkdir -p out
docker run --rm --cpus=3 --name osrr_mlcur -v $PWD/out:/out osrr/intuitive-robots__ml-cur:demo
# options: -e SEEDS="0 1 2" ; -e EVAL_ONLY=1 (skip the notebooks)
```

The files in `out/` are created by root inside the container. Use `chown` afterwards if needed.

## Limitations / notes

- Not replicable from this repo: the table-tennis task (MuJoCo simulation plus the RL-agent dataset) and the real Franka obstacle-avoidance task (teleoperation data, MuJoCo twin). These cover all of the paper's quantitative figures (Figs. 3-5) and the ablation Table I. The baselines EIM, MDN and NFlow are not in the repo either. The ablation variants (no data weights, locality violation, no responsibilities) are not exposed by the public API.
- The planar-reacher metrics are my own instantiation of the paper's obstacle-avoidance metrics:
  - collision = any point on a link inside an obstacle rectangle (as drawn by `planar_vis`);
  - MDE = end-effector to target distance over collision-free samples;
  - success = collision-free and error < 0.5.
  The paper gives no numbers for the planar task.
- 1-NN/10-NN are simple sklearn baselines: they return the training action of a randomly chosen neighbour among the k nearest. On this dense, noise-free toy dataset they are essentially perfect.
- ML-Cur with the notebook settings (random init, 10 iterations) is seed-sensitive on U-GMM: 6/10 seeds put both components on true modes (in-mode rate > 0.9 in 5/10), while the others leave a component on the averaged region. k-means init (a public API option) or more iterations makes it reliable. The public API always uses seed 0, which happens to work in the notebooks.
- Timings: the full demo takes 17.6 s and one fit takes 0.1-0.15 s, CPU only, `--cpus=3`, host load average about 9.3.
