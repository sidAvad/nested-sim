"""Posterior z-score (Rap/Ras only, real measured PVR/SVR ground truth) for the
nested-sim-trained (lofi+hifi) models, evaluated on the real 802-patient cohort
(/home/sa4604/data/real_data/onebeat_300patients) -- NOT the hifi stand-in, the
genuine real-patient data.

Counterpart to cv-sbi-spin/scripts/eval_zscore_shrinkage{_v3,_patha_v3}.py and
cv-dann-sbi/scripts/eval_{zscore_shrinkage,gibbs_zscore_shrinkage}.py, consolidated
into one script (same --method dispatch as eval_pretrained_lofihifi.py) since all
five methods' real-patient z-score eval is otherwise identical bookkeeping.

shrinkage = 1 - (posterior_var / prior_var)   -- 0 = learned nothing, 1 = collapsed to a point
z         = (posterior_mean - true_theta) / posterior_std

Like eval_pretrained_lofihifi.py, overrides two things the original real-patient
eval scripts assume (binary-set-trained models): stats = nested-sim's own
lofi_train/norm_stats.json, prior bounds = nested_sim.params.THETA_BOUNDS (not
load_prior_bounds(), which reads the binary set's own manifest).

A Gibbs run is restricted to its own held-out TEST patients -- but ONLY when those
patients are actually these patients. The split recorded in gibbs_metric.json names
whatever cohort that run calibrated its metric on, and for every nested-sim-era arm that
cohort is the hifi STAND-IN (hifi_v2_for_spin_real_3k, entries named "sim_*"), not the
802 real files (named "000001" and so on). Blindly intersecting the two, as this script
used to, silently selects ZERO patients. So the filter is applied only if the recorded
split overlaps the real cohort at all, and which branch was taken is printed; when there
is no overlap all 802 are used, because the run genuinely never saw them.

METHODS is imported from eval_pretrained_lofihifi rather than restated here. The hand-
maintained copy that used to live in this file had drifted to the 300k-era models and
carried none of the headline-roster arms, which is the failure mode a second copy of a
lookup table always has.

w on real patients: there is no truth-anchored row for the real cohort in W_TRUTH (that
table covers lofi_test / hifi_v2_test / hifi_v2strong_test only), so --gibbs-w must be
chosen rather than resolved. It defaults to 2.48, the value the headline roster's
"wreal248" evaluations use. Plain-NPE arms ignore it: they carry no w channel.

Usage:
    PY=/home/sa4604/projects/cv-sbi-spin/.venv/bin/python3
    $PY eval_zscore_real_lofihifi.py --method npe-gibbs-v2realcal-phicond-3M-lofihifi \
        --gibbs-epoch 600
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HOME = Path.home()
DATA = HOME / "outputs/nested-sim/data"
OUT = HOME / "results/nested-sim/pretrained_eval_lofihifi_realpatients"
STATS_PATH = DATA / "lofi_train/norm_stats.json"

# The five entries this file used to own. Kept as overrides because two of them
# ("spin-pathA/D") are dispatch aliases for ONE run and do not exist in the pretrained
# table, and "npe-gibbs-lofihifi" resolves differently there.
LEGACY = {
    "npe-baseline-lofihifi": ("cv-dann-sbi", "exp-npe-baseline_nestedsim-lofihifi_cvdannsbi", None),
    "npe-noise-lofihifi": ("cv-dann-sbi", "exp-npe-noise-baseline_nestedsim-lofihifi_cvdannsbi_300k400ep", None),
    "spin-pathD-lofihifi": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300ksims-3kreal-400ep", None),
    "spin-pathA-lofihifi": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300ksims-3kreal-400ep", None),
    "npe-gibbs-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi_300k", None),
}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pretrained_lofihifi import METHODS as _PRE_METHODS  # noqa: E402
METHODS = {**_PRE_METHODS, **LEGACY}


def load_prior_bounds_nestedsim(keys):
    sys.path.insert(0, str(HOME / "projects/nested-sim"))
    from nested_sim.params import THETA_BOUNDS, to_binary_names  # noqa: E402
    bin_bounds = to_binary_names(THETA_BOUNDS)
    lo_t = torch.tensor([bin_bounds[k][0] for k in keys], dtype=torch.float32)
    hi_t = torch.tensor([bin_bounds[k][1] for k in keys], dtype=torch.float32)
    return lo_t, hi_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--gibbs-w", type=float, default=2.48,
                    help="tempering w for Gibbs arms on the REAL cohort. Not resolved "
                         "from W_TRUTH: that table has rows for the simulated levels "
                         "only. 2.48 is the roster's wreal248 value. Ignored by "
                         "plain-NPE arms, which have no w channel.")
    ap.add_argument("--gibbs-epoch", type=int, default=None,
                    help="evaluate a periodic checkpoint (e.g. 600) instead of the "
                         "final weights; the epoch subdir carries its own metric")
    ap.add_argument("--ckpt-ts", default=None,
                    help="override the METHODS entry's checkpoint timestamp")
    ap.add_argument("--tag", default=None,
                    help="write under <method>__<tag>, so a swept w does not overwrite")
    a = ap.parse_args()

    repo, run, ckpt = METHODS[a.method]
    sys.path.insert(0, str(HOME / "results" / repo / "scripts"))
    import eval_common as ec  # noqa: E402  (the repo's own eval helpers -- cv-dann-sbi's for
                              # the three cv-dann-sbi methods, cv-sbi-spin's for the two SPIN ones)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = ec.load_stats(STATS_PATH)
    keys = list(ec.PARAM_KEYS_INFER)
    lo_t, hi_t = load_prior_bounds_nestedsim(keys)
    all_patients, _ = ec.load_patients(stats)

    if a.method.startswith(("npe-gibbs", "npe-plain")) and a.method != "npe-gibbs-lofihifi":
        # Same loader as eval_pretrained_lofihifi: these checkpoints pickle their
        # conditioner module, so every class train_gibbs_npe defined under __main__ has
        # to resolve under __main__ here or torch.load fails on an attribute lookup.
        import eval_gibbs_sweep as eg  # noqa: E402
        from train_gibbs_npe import WEmbed, WFiLM, PhiCNN  # noqa: E402
        for _c in (WEmbed, WFiLM, PhiCNN):
            setattr(sys.modules["__main__"], _c.__name__, _c)
        ckpt = a.ckpt_ts or ckpt
        if ckpt:
            gibbs_ckpt = eg.OUTPUTS_ROOT / run / "checkpoints" / ckpt
            if not gibbs_ckpt.is_dir():
                raise SystemExit(f"no such checkpoint directory: {gibbs_ckpt}")
        else:
            gibbs_ckpt = eg.resolve_gibbs_ckpt(run, a.gibbs_epoch)
        if a.gibbs_epoch:
            gibbs_ckpt = gibbs_ckpt / f"epoch{a.gibbs_epoch:04d}"
            if not (gibbs_ckpt / "flow_net.pt").exists():
                raise SystemExit(f"no flow_net.pt under {gibbs_ckpt}")
        print(f"  gibbs ckpt {gibbs_ckpt}")
        enc, flow, wemb, _, meta = eg.load_gibbs_models(gibbs_ckpt, device)
        plain = bool(meta.get("plain_npe"))

        # Restrict to held-out patients only if the recorded split is about THIS cohort.
        # For every nested-sim-era arm it is not -- the metric was calibrated on the
        # hifi stand-in, whose entries are named "sim_*" -- and intersecting regardless
        # selects nothing at all.
        recorded = set(meta.get("test_patients") or [])
        overlap = {p["file"] for p in all_patients} & recorded
        if overlap:
            patients = [p for p in all_patients if p["file"] in recorded]
            print(f"  restricted to {len(patients)} held-out real patients "
                  f"(recorded split overlaps this cohort)")
        else:
            patients = all_patients
            print(f"  all {len(patients)} real patients: the run's recorded "
                  f"calib/test split names a DIFFERENT cohort "
                  f"({len(recorded)} entries, e.g. {sorted(recorded)[:2]}), so none of "
                  f"these patients was seen during fitting")

        if plain:
            logw = 0.0
            print(f"  plain NPE (no w channel) -- --gibbs-w {a.gibbs_w:g} ignored")
        else:
            from eval_pretrained_lofihifi import clamp_w_to_window  # noqa: E402
            w_used, w_asked = clamp_w_to_window(a.gibbs_w, gibbs_ckpt)
            if abs(w_used - w_asked) > 1e-9:
                print(f"  w {w_asked:g} CLAMPED to {w_used:g}: outside the trained "
                      f"log-w window, where the embedding extrapolates")
            logw = np.log(w_used)
            print(f"  cond_mode={meta.get('cond_mode')}  w={w_used:g}")
        x_avg = torch.stack([p["x_avg"] for p in patients])
        theta_means, samples, accept = eg.run_posterior_inference_w(
            enc, flow, wemb, x_avg, logw, lo_t, hi_t, a.n_samples, device)
    elif a.method == "npe-gibbs-lofihifi":
        import eval_gibbs_sweep as eg  # noqa: E402
        from train_gibbs_npe import WEmbed  # noqa: E402
        sys.modules["__main__"].WEmbed = WEmbed
        ckpt_dir = eg.resolve_gibbs_ckpt(run)
        enc, flow, wemb, metric, meta = eg.load_gibbs_models(ckpt_dir, device)
        test_set = set(meta["test_patients"])
        patients = [p for p in all_patients if p["file"] in test_set]
        print(f"Gibbs NPE: {len(patients)} held-out test patients / {len(test_set)} expected "
              f"(of {len(all_patients)} total; w_hat={meta['w_hat']:.4g}, evaluating at w={a.gibbs_w:.4g})")
        x_avg = torch.stack([p["x_avg"] for p in patients])
        theta_means, samples, accept = eg.run_posterior_inference_w(
            enc, flow, wemb, x_avg, np.log(a.gibbs_w), lo_t, hi_t, a.n_samples, device)
    else:
        patients = all_patients
        print(f"{a.method}: {len(patients)} real patients (all -- never touched during fitting)")
        if repo == "cv-dann-sbi":
            m = ec.load_models(run, device)
            theta_means, samples, accept = ec.run_posterior_inference(
                m["encoder"], m["flow_net"], patients, lo_t, hi_t, a.n_samples, device)
        else:
            import eval_common_v3 as ec3  # noqa: E402
            m = ec3.load_models(run, device, checkpoint_ts=ckpt)
            if a.method == "spin-pathD-lofihifi":
                theta_means, samples, accept = ec3.run_posterior_inference_sr_direct(
                    m["encoder_real"], m["flow_real"], m["G_sr"], m["apply_G"],
                    patients, lo_t, hi_t, a.n_samples, device)
            else:
                theta_means, samples, accept = ec.run_posterior_inference(
                    m["encoder"], m["flow_net"], m["G_rs"], m["apply_G"],
                    patients, lo_t, hi_t, a.n_samples, device)
    print(f"  accept rate: median {np.median(accept):.3f}  "
          f"degenerate (zero acceptance) {int((np.asarray(accept) == 0).sum())}")

    idx = {k: keys.index(k) for k in ["Rap", "Ras"]}
    gt = {
        "Rap": np.array([p["gt"].get("Rap", p["gt"].get("PVR", np.nan)) for p in patients]),
        "Ras": np.array([p["gt"].get("Ras", p["gt"].get("SVR", np.nan)) for p in patients]),
    }
    lo_np, hi_np = lo_t.numpy(), hi_t.numpy()

    npz_data = {}
    for key in ["Rap", "Ras"]:
        pi = idx[key]
        prior_var = (hi_np[pi] - lo_np[pi]) ** 2 / 12.0
        post_samples = samples[:, :, pi]
        post_mean = post_samples.mean(axis=1)
        post_std = post_samples.std(axis=1)
        true = gt[key]
        valid = ~np.isnan(true) & (true >= 0) & (post_std > 0)

        shrinkage = 1.0 - (post_std[valid] ** 2 / prior_var)
        z = (post_mean[valid] - true[valid]) / post_std[valid]
        npz_data[f"{key}_shrinkage"] = shrinkage
        npz_data[f"{key}_z"] = z
        print(f"  {key}: n={valid.sum()}  median |z|={np.median(np.abs(z)):.3f}  "
              f"frac |z|>2={(np.abs(z) > 2).mean():.3f}  median shrinkage={np.median(shrinkage):.3f}")

    d = OUT / (f"{a.method}__{a.tag}" if a.tag else a.method)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "zscore_shrinkage_data.npz", **npz_data)
    # The posterior itself, not just the two-parameter z-score summary: on real patients
    # only Rap and Ras have measured ground truth, so every other inferred quantity is
    # only available here. Without this the run has to be repeated to look at anything
    # else.
    np.savez_compressed(
        d / "posteriors.npz", param_keys=np.array(keys), theta_means=theta_means,
        samples=samples, accept=np.asarray(accept),
        patient_files=np.array([p["file"] for p in patients]),
        method=a.method, gibbs_w=float(a.gibbs_w),
        gibbs_epoch=(-1 if a.gibbs_epoch is None else a.gibbs_epoch))
    print(f"Saved: {d / 'zscore_shrinkage_data.npz'}")
    print(f"Saved: {d / 'posteriors.npz'}  "
          f"({samples.shape[0]} patients x {samples.shape[1]} draws x "
          f"{samples.shape[2]} params)")


if __name__ == "__main__":
    main()
