"""Exercise the demo helper modules (u_gmm_demo, planar_robot_demo) headless."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/ml-cur/demo")
from u_gmm_demo import gmm_dataset
from u_gmm_demo.gmm_vis import Gmm2dVisualizer
from planar_robot_demo import planar_dataset, planar_vis

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
d = gmm_dataset.create_default_gmm_set()
print("[demo]   U-GMM data: train", d.train_samples.shape, "test", d.test_samples.shape,
      "true test loglik %.3f" % d.model.log_likelihood(d.test_samples))
Gmm2dVisualizer().plot_model(d.model, data=d.train_samples, title="U-GMM training data")
plt.savefig(os.path.join(out, "script_ugmm_data.png")); plt.close("all")
r = gmm_dataset.RandomGMMData(2, 4, (-3, 3), 0.3, 1000, 500, seed=1)
print("[demo]   RandomGMMData: train", r.train_samples.shape)
tc, tp, ec, ep = planar_dataset.planar_train_test()
print("[demo]   planar data: train", tc.shape, tp.shape, "test", ec.shape, ep.shape)
planar_vis.visualize(tp[::20], tc[::20], title="Planar reacher training data")
plt.savefig(os.path.join(out, "script_planar_data.png")); plt.close("all")
