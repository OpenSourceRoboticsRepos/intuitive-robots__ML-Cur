# CLAUDE.md

## What this is
`ml_cur` -- implementation of ML-Cur (Li et al., "Curriculum-Based Imitation of Versatile Skills", ICRA 2023).
ML-Cur fits mixture models (GMM, mixture of linear experts) with per-component, per-sample curriculum
weights and an entropy bonus whose scale is auto-tuned per component from a minimum number of effective
samples (dual optimised with L-BFGS). Pure NumPy/SciPy/autograd/nlopt, no deep learning, CPU only.
Only the two toy tasks (U-shaped GMM, 10-DoF planar reacher with obstacles) are in the repo; the
table-tennis and Franka obstacle-avoidance datasets/simulations of the paper are not released.

## Build / install
`pip install .` (requires Python >= 3.10, the code uses `int | float` annotations).
Dependencies: numpy, scipy, scikit-learn, autograd, nlopt (matplotlib for the demos).

## Run
- `demo/demo_gmm.ipynb`: EM vs ML-Cur GMM (2 components) on a 3-mode U-shaped GMM.
- `demo/demo_planar.ipynb`: EM LinEMM vs ML-Cur LinMoE (2 components) on the planar reacher
  (`demo/planar_robot_demo/planar_data.npz`: 1780 train / 200 test demos, context = 2D target).
Notebooks import `u_gmm_demo` / `planar_robot_demo`, so run them with cwd `demo/`.

## Architecture
- `ml_cur/public.py`: scikit-learn-like front ends `EmGmm`, `MlCurGmm`, `EmLinEmm`, `MlCurLinMoe`
  (note: the init seed is hard-coded to 0 in `fit`; use `ml_cur.distribution.factory` for other seeds).
- `ml_cur/distribution/`: marginals (Gaussian, Categorical), linear conditionals (LinCondGaussian, softmax gating),
  mixtures (GMM, LinEMM = gated linear experts, LinMOE = experts with Gaussian context components),
  `factory.py` (random / k-means initialisation).
- `ml_cur/learner/`: `em.py` (EM baselines), `ml_cur.py` (static alpha), `ml_cur_dual.py`
  (auto-tuned alpha via H_min = log n_eff, the variant used by the public API).
- `ml_cur/util/`: weighted linear regression, nlopt-based softmax gating fit.

## Docker (OSRR replication)
- `Dockerfile` (python:3.10-slim, pinned early-2023 pip versions, thread limits = 3), `.dockerignore`.
- `docker/run_demo.sh` (default CMD): executes both notebooks headless with nbconvert, saves their figures,
  exercises the demo modules, runs `docker/eval_toy.py` and prints `[demo] RESULT: PASS|FAIL`.
- `docker/eval_toy.py`: EM vs ML-Cur (random and k-means init) vs 1-NN/10-NN over several seeds;
  U-GMM: test log-likelihood, components on a true mode, in-mode sample rate; planar reacher:
  collision rate, mean distance error, success rate, conditional test log-likelihood. CSV in `/out`.
```
docker build --progress=plain -t osrr/intuitive-robots__ml-cur:demo .
docker run --rm --cpus=3 -v $PWD/out:/out osrr/intuitive-robots__ml-cur:demo
```
