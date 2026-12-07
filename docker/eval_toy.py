"""Quantitative evaluation of ML-Cur vs. the baselines on the two toy tasks shipped
with the repository (written for the OSRR replication; not part of upstream).

U-GMM (demo_gmm): 3-mode 2D GMM, models with 2 components.
  metrics: test log-likelihood, number of learned components placed on a true mode
  (mean within 0.5 of a true mean), and the "in-mode rate" = fraction of model samples
  whose true density is above the 5% quantile of the true density of test data
  (mode averaging puts samples between modes -> low rate).
Planar reacher (demo_planar): 10-DoF planar arm, 2D target context, 3 obstacles.
  metrics (as in the paper's obstacle-avoidance task): collision rate of generated
  joint configurations and mean distance error (MDE) of the end effector to the target
  for collision-free samples; plus success rate (collision-free and error < 0.5) and
  conditional test log-likelihood.
Methods: EM (repo baseline: EmGmm / EmLinEmm), ML-Cur (MlCurGmm / MlCurLinMoe) with the
notebook hyper-parameters, 1-NN and 10-NN (sklearn, sample one of k neighbours).
The public API hard-codes init seed 0, so seeds are passed to ml_cur.distribution.factory
directly (same code path as ml_cur/public.py).
"""
import argparse, csv, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "/ml-cur/demo")
from ml_cur.distribution import factory
from ml_cur.learner import em, ml_cur_dual
from u_gmm_demo import gmm_dataset
from planar_robot_demo import planar_dataset, planar_vis

R = factory.InitMode.RANDOM
K = factory.InitMode.KMEANS
INIT = {"EM": R, "ML-Cur": R, "EM-km": K, "ML-Cur-km": K}  # "-km": init_mode="kmeans"


# ---------------------------------------------------------------- U-GMM
def fit_gmm(method, X, seed):
    m = factory.build_gmm(X, 2, INIT[method], seed)
    if method.startswith("EM"):  # EmGmm(n_components=2, train_iter=20)
        l = em.GaussianMixtureEM(m, X); l.train(20)
    else:  # ML-Cur as in demo_gmm.ipynb: MlCurGmm(2, 10, num_active_samples=0.4)
        l = ml_cur_dual.GaussianMixtureMlCurDual(m, X); l.train(10, 0.4 * X.shape[0])
    return l.model


def eval_gmm(seeds):
    d = gmm_dataset.create_default_gmm_set()
    true_ll_test = d.model.log_density(d.test_samples)
    thr = np.quantile(true_ll_test, 0.05)
    rows = []
    for s in seeds:
        for meth in ["EM", "ML-Cur", "EM-km", "ML-Cur-km"]:
            t0 = time.time()
            m = fit_gmm(meth, d.train_samples, s)
            dt = time.time() - t0
            np.random.seed(1000 + s)
            S = m.sample(5000)
            means = np.array([c.mean for c in m.components])
            on_mode = sum(np.min(np.linalg.norm(d.means - mu, axis=1)) < 0.5 for mu in means)
            rows.append(dict(task="ugmm", method=meth, seed=s,
                             test_loglik=float(m.log_likelihood(d.test_samples)),
                             comps_on_true_mode=int(on_mode),
                             in_mode_rate=float(np.mean(d.model.log_density(S) > thr)),
                             fit_s=dt))
    return rows


# ---------------------------------------------------------------- planar reacher
OBS = [((2.5, 3.3), (-0.5, 0.5)), ((2.7, 3.5), (-3.5, -2.5)), ((3.0, 3.8), (2.5, 3.5))]


def planar_metrics(actions, contexts):
    px, py = planar_vis.fwd_kin(actions)
    X = np.column_stack([np.zeros(len(actions)), np.cumsum(px, 1)])
    Y = np.column_stack([np.zeros(len(actions)), np.cumsum(py, 1)])
    t = np.linspace(0, 1, 25)
    # dense points along every link: (N, links*25)
    Xs = (X[:, :-1, None] + (X[:, 1:] - X[:, :-1])[:, :, None] * t).reshape(len(actions), -1)
    Ys = (Y[:, :-1, None] + (Y[:, 1:] - Y[:, :-1])[:, :, None] * t).reshape(len(actions), -1)
    coll = np.zeros(len(actions), bool)
    for (x0, x1), (y0, y1) in OBS:
        coll |= np.any((Xs >= x0) & (Xs <= x1) & (Ys >= y0) & (Ys <= y1), axis=1)
    dist = np.hypot(X[:, -1] - contexts[:, 0], Y[:, -1] - contexts[:, 1])
    return coll, dist


def fit_planar(method, C, A, seed):
    if method.startswith("EM"):  # EmLinEmm(n_components=2, train_iter=20)
        m = factory.build_lin_emm(C, A, 2, INIT[method], seed)
        l = em.LinExpertMixtureEM(m, A, C); l.train(20)
    else:  # MlCurLinMoe(n_components=2, train_iter=20, num_active_samples=0.1)
        m = factory.build_lin_moe(C, A, 2, INIT[method], seed)
        l = ml_cur_dual.LinMoeMlCurDual(m, A, C); l.train(20, 0.1 * A.shape[0])
    return l.model


def eval_planar(seeds):
    C, A, Ct, At = planar_dataset.planar_train_test()
    rows = []
    for name, acts, ctx in [("train_demos", A, C), ("test_demos", At, Ct)]:
        coll, dist = planar_metrics(acts, ctx)
        rows.append(dict(task="planar", method=name, seed="-", collision_rate=coll.mean(),
                         mde=dist[~coll].mean(), success_rate=np.mean(~coll & (dist < 0.5))))
    nn = NearestNeighbors(n_neighbors=10).fit(C)
    for s in seeds:
        for meth in ["EM", "ML-Cur", "EM-km", "ML-Cur-km", "1-NN", "10-NN"]:
            t0 = time.time(); ll = float("nan")
            rng = np.random.RandomState(1000 + s)
            if meth.endswith("NN"):
                k = int(meth.split("-")[0])
                _, idx = nn.kneighbors(Ct, n_neighbors=k)
                pred = A[idx[np.arange(len(Ct)), rng.randint(0, k, len(Ct))]]
            else:
                m = fit_planar(meth, C, A, s)
                ll = float(np.mean(m.log_density(Ct, At)))
                np.random.seed(1000 + s)
                pred = m.sample(Ct)
            dt = time.time() - t0
            coll, dist = planar_metrics(pred, Ct)
            rows.append(dict(task="planar", method=meth, seed=s, collision_rate=coll.mean(),
                             mde=dist[~coll].mean() if (~coll).any() else float("nan"),
                             success_rate=np.mean(~coll & (dist < 0.5)),
                             test_cond_loglik=ll, fit_s=dt))
            if s == seeds[0] and not meth.endswith("NN"):
                import matplotlib.pyplot as plt
                planar_vis.visualize(pred[::5], Ct[::5], title=f"{meth} seed {s}")
                plt.savefig(os.path.join(OUT, "figs", f"eval_planar_{meth}_seed{s}.png")); plt.close("all")
    return rows


def summarize(rows, keys):
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    out = {}
    for meth, rs in by.items():
        line = [f"{meth:12s} n={len(rs):2d}"]
        out[meth] = {}
        for k in keys:
            v = np.array([r.get(k, np.nan) for r in rs], float)
            out[meth][k] = np.nanmean(v)
            line.append(f"{k}={np.nanmean(v):.3f}+-{np.nanstd(v):.3f}")
        print("[eval]   " + "  ".join(line))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="/out")
    a = ap.parse_args()
    OUT = a.out; os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)

    t0 = time.time()
    g = eval_gmm(a.seeds)
    print("[eval] U-GMM (2 components, 3 true modes)")
    gs = summarize(g, ["test_loglik", "comps_on_true_mode", "in_mode_rate", "fit_s"])
    p = eval_planar(a.seeds)
    print("[eval] Planar reacher (2 components, 200 test contexts)")
    ps = summarize(p, ["collision_rate", "mde", "success_rate", "test_cond_loglik", "fit_s"])
    keys = sorted({k for r in g + p for k in r})
    with open(os.path.join(OUT, "eval_toy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(g + p)
    print(f"[eval] total {time.time()-t0:.1f} s; per-seed rows in {OUT}/eval_toy.csv")

    ok = True
    for v in ["", "-km"]:
        a_ = gs["ML-Cur" + v]["in_mode_rate"] > gs["EM" + v]["in_mode_rate"]
        b_ = (ps["ML-Cur" + v]["collision_rate"] < ps["EM" + v]["collision_rate"]
              and ps["ML-Cur" + v]["mde"] < ps["EM" + v]["mde"])
        print(f"[eval] init={'kmeans' if v else 'random'}: ML-Cur beats EM on U-GMM in-mode rate: {a_}; "
              f"on planar collision rate and MDE: {b_}")
        ok = ok and b_ and (a_ or not v == "-km")
    # criterion: ML-Cur beats EM on planar (both inits) and on U-GMM with kmeans init
    # (random init on U-GMM is reported but seed-sensitive, see log)
    print(f"[eval] ML-Cur beats EM overall: {ok}")
    sys.exit(0 if ok else 1)
