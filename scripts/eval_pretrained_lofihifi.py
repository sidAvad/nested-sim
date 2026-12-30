"""Evaluate the nested-sim-trained (lofi+hifi) models on the nested test sets.

Same structure/output format as eval_pretrained.py, adapted for the models trained
in this project's lofi/hifi benchmark round (2026-10-13/19) instead of the original
binary-10M-simset-trained models:

  npe-baseline-lofihifi  cv-dann-sbi exp-npe-baseline_nestedsim-lofihifi_cvdannsbi
                         (300k lofi sims, 400ep)              x -> encoder -> flow
  npe-noise-lofihifi     cv-dann-sbi exp-npe-noise-baseline_nestedsim-lofihifi_cvdannsbi_300k400ep
                         (300k lofi sims, 400ep, 11dB noise)  x -> encoder -> flow
  spin-pathD-lofihifi    cv-sbi-spin exp-v3d_spin_nestedsim-lofihifi_300ksims-3kreal-400ep
                         (300k lofi sims, 3k hifi "real", 400ep, final ep400 checkpoint)
                         x -> G_sr -> encoder_real -> flow_real
  spin-pathA-lofihifi    same run/checkpoint              x -> G_rs -> encoder_sim -> flow_sim
  npe-gibbs-lofihifi     cv-dann-sbi exp-gibbs-baseline_nestedsim-lofi_cvdannsbi_300k
                         (300k lofi sims)  [encoder(x), w_embed(log w)] -> flow,
                         at --gibbs-w (default 5.917, this model's own w_hat --
                         NOT the original binary-set model's 5.374)
  spin-singleflow-lofihifi  cv-sbi-spin exp-spin-singleflow_nestedsim-lofihifi_300ksims-3kreal-mixup-400ep
                         (exp/wdgrl-grl single shared-encoder+flow arch, no Path A/D split,
                         300k lofi sims, 3k hifi "real", mixup, 400ep)
                         x -> G_rs -> encoder -> flow (only one inference path)
  npe-dann-lofihifi      cv-dann-sbi exp-dann-wdgrl_nestedsim-lofihifi_cvdannsbi_300ksims-3kreal-400ep
                         (WDGRL DANN, 300k lofi sims, 3k hifi "real", 400ep)
                         x -> encoder -> flow

Two things these models need that the original eval_pretrained.py doesn't provide,
since it was built for binary-set-trained models:
  - norm_stats: these models were trained on nested-sim's own lofi_train/norm_stats.json
    (the binary set's norm_stats.json doesn't fit lofi/hifi's distribution -- see
    nested-sim/README.md's "Datasets" section) -- passed via --stats-path.
  - prior bounds: ec.load_prior_bounds() reads the binary set's own manifest (not
    available on all machines, and wrong prior anyway for lofi/hifi) -- built instead
    directly from nested_sim.params.THETA_BOUNDS (confirmed identical to
    PARAM_KEYS_INFER's 24-key binary naming earlier this session).

Run with the shared venv that has torch+h5py+scipy for all three repos, e.g.
  /home/sa4604/projects/cv-sbi-spin/.venv/bin/python3 scripts/eval_pretrained_lofihifi.py --method spin-pathD-lofihifi
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probscores as ps  # noqa: E402

HOME = Path.home()
DATA = HOME / "outputs/nested-sim/data"
OUT = HOME / "results/nested-sim/pretrained_eval_lofihifi"
STATS_PATH = DATA / "lofi_train/norm_stats.json"

METHODS = {
    "npe-baseline-lofihifi": ("cv-dann-sbi", "exp-npe-baseline_nestedsim-lofihifi_cvdannsbi", None),
    "npe-noise-lofihifi": ("cv-dann-sbi", "exp-npe-noise-baseline_nestedsim-lofihifi_cvdannsbi_300k400ep", None),
    # The same 11dB-noise recipe at 980k sims / 100 epochs, against npe-noise-lofihifi's
    # 300k / 400. Not a clean data-scale A/B -- 191k gradient steps against 234k, 18%
    # fewer -- but close enough in steps that a large move is attributable to the data.
    # It exists to test whether a misspecification-blind baseline converts extra
    # simulation budget into hifi skill, or only into lofi skill.
    "npe-noise-980k-lofihifi": ("cv-dann-sbi", "exp-npe-noise-baseline_nestedsim-lofihifi_cvdannsbi", None),
    # The matched-budget baseline: 980k sims / 800 epochs, the same budget as every
    # Gibbs arm, against the roster's 300k / 400ep point. Carries epoch0100..epoch0800
    # snapshots (--gibbs-epoch does not apply here; use --ckpt-ts <ts> to target one).
    "npe-noise-980k800-lofihifi": ("cv-dann-sbi", "exp-npe-noise-980k-800ep_nestedsim-lofihifi_cvdannsbi", None),
    # Epoch-matched partner for npe-noise-lofihifi (300k / 400ep): the same 980k run at
    # its epoch0400 snapshot. eval_common.resolve_run_dir is a plain join under
    # ~/outputs/cv-dann-sbi, and the snapshot dir holds encoder.pt + flow_net.pt with the
    # same names as a run root, so pointing "run" at the subdirectory loads it directly.
    # Epoch-matched is NOT step-matched: 400 epochs on 980k is 766k gradient steps
    # against 234k on 300k.
    "npe-noise-980k-ep400-lofihifi": ("cv-dann-sbi", "exp-npe-noise-980k-800ep_nestedsim-lofihifi_cvdannsbi/checkpoints/20261209-190745/epoch0400", None),
    "spin-pathD-lofihifi": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300ksims-3kreal-400ep", None),
    "spin-pathA-lofihifi": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300ksims-3kreal-400ep", None),
    "npe-gibbs-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi_300k", None),
    # --clamp-info-gap --freeze-scalars rerun (fixes the inverted-gap anomaly found in the
    # uncorrected run above -- see experiments.csv-equivalent discussion this session,
    # 2026-10-20). checkpoint_ts=None resolves to the final untagged epoch-415 folder
    # (resolve_checkpoint_dir excludes the tagged _calib_ep* snapshots by default).
    "spin-pathD-lofihifi-clamped": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300k3kreal_clamped", None),
    "spin-pathA-lofihifi-clamped": ("cv-sbi-spin", "exp-v3d_spin_nestedsim-lofihifi_300k3kreal_clamped", None),
    "spin-singleflow-lofihifi": ("cv-sbi-spin", "exp-spin-singleflow_nestedsim-lofihifi_300ksims-3kreal-mixup-400ep", None),
    "npe-dann-lofihifi": ("cv-dann-sbi", "exp-dann-wdgrl_nestedsim-lofihifi_cvdannsbi_300ksims-3kreal-400ep", None),
    # Gibbs retrained over log w ~ U[0.05, 50] (sn_ceiling 10, 980k lofi, ep800). The
    # earlier gibbs run's window [0.755, 75.5] excludes both high-fidelity levels'
    # calibrated w, so only this one can be conditioned at them.
    "npe-gibbs-w005to50-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf800-w005to50", None),
    # the longest-trained Gibbs runs (980k sims, bounded-nsf, sn_ceiling 10). Their window is
    # the earlier [0.755, 75.5], which holds lofi's w=7.5539 but not either high-fidelity
    # level's, so on those sets w is clamped to the window edge -- see clamp_w_to_window.
    "npe-gibbs-1600-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf1600-nolip", None),
    "npe-gibbs-800nolip-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf800-nolip", None),
    # repo is the source of eval_common (PARAM_KEYS_INFER, load_stats) only; the MDN itself
    # comes from cv-dann-sbi-gibbs/baselines/sun_routeA via routeA_infer.
    "sun-routeA-lofihifi": ("cv-dann-sbi", "exp-sun-routeA_nestedsim-lofi_mdn-w1024", None),
    # The same Route A recipe at 2.985M sims, the data scale the 3M Gibbs arms use. Its
    # score net needed lr 5e-4 rather than 1e-3: at 1e-3 it collapsed to the trivial
    # zero-score solution (loss ~1.0) at ep26.
    "sun-routeA-3M-lofihifi": ("cv-dann-sbi", "exp-sun-routeA-3M_nestedsim-lofi_mdn", None),
    # Route A with upstream's own RouteA_NPE.py call-site MDN arch (9 components,
    # 3 layers, batch 128, 500 ep) on the same w1024 pairs.
    "sun-routeA-callsite": ("cv-dann-sbi", "exp-sun-routeA_nestedsim-lofi_mdn-w1024-callsite", None),
    # Fully verbatim arm: 128-wide score net + upstream's Lgmcmc x clamp + call-site MDN.
    "sun-routeA-verbatim": ("cv-dann-sbi", "exp-sun-routeA_nestedsim-lofi_mdn-verbatim128", None),
    # Upstream score-net capacity (128 wide) with the repaired x clamp, isolating the
    # clamp from the capacity fix.
    "sun-routeA-w128fix": ("cv-dann-sbi", "exp-sun-routeA_nestedsim-lofi_mdn-w128-fixedclamp", None),
    # Gibbs with M, ell and w_hat calibrated on the hifi_v2strong stand-in rather than
    # on real patients: w window [0.135, 13.5], d_eff 156, w_hat 1.352.
    "npe-gibbs-v2strongcal-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2strongcal_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # Gibbs with M, ell and w_hat calibrated on the hifi_v2 realistic stand-in:
    # w window [0.186, 18.63], d_eff 156, w_hat 1.863.
    "npe-gibbs-v2realcal-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # Route A's call-site MDN trained on the pre-Langevin bank pairs instead of the
    # synthesized ones: the same architecture with the sampler's decorrelation removed.
    "sun-routeA-cleanpairs": ("cv-dann-sbi", "exp-sun-routeA_nestedsim-lofi_mdn-cleanpairs", None),
    # Flow-expressiveness 2x2: MAF (304,880 flow params) against bounded NSF (3,785,632)
    # at 400 and 800 epochs, all four on the real-patient-calibrated metric (w_hat 7.5539,
    # window [0.755, 75.5]) with the default sn_ceiling 2.0. Not the -nolip BNSF runs,
    # which use sn_ceiling 10 and would confound the flow with the encoder constraint.
    # hifi_v2_test's w = 1.033 sits inside the window, so the realistic level is evaluated
    # unclamped and is directly comparable to the v2realcal family (both at w = 1.033).
    # Only hifi_v2strong's 0.565 is clamped, to the 0.755 lower edge.
    "npe-gibbs-maf400-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-ep400", None),
    "npe-gibbs-maf800-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-ep800", None),
    "npe-gibbs-bnsf400-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf400", None),
    "npe-gibbs-bnsf800-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # Noise-model arms on the v2realcal frozen metric. lr29proj/lr29full add the rank-29
    # low-rank enrichment Sigma_c = I + U diag(a) U^T (projected / full); wpaired keeps
    # Sigma_c = I and only recentres the w window on the theta-paired w = 0.713, so it is
    # the w-only control that makes the two lr29 arms interpretable. Target epoch with
    # --gibbs-epoch; all three carry epoch0100..epoch0800 snapshots.
    "npe-gibbs-lr29proj-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-lr29proj_nestedsim-lofi_cvdannsbi-bnsf800", None),
    "npe-gibbs-lr29full-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-lr29full_nestedsim-lofi_cvdannsbi-bnsf800", None),
    "npe-gibbs-wpaired-lofihifi": ("cv-dann-sbi", "exp-gibbs-wpaired_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # Route A's mixture head (133,640 density params) on our CNN encoder, trained with
    # their optimizer settings: head lr 1e-3 against the 1e-4 every other arm uses. The
    # only arm at a different learning rate, so the only one that can separate "the
    # hifi/lofi trajectory is a property of the objective" from "it depends on how fast
    # you optimise". Unbounded support, so draws outside the prior box are rejected.
    "npe-gibbs-mdn-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-mdn_nestedsim-lofi_cvdannsbi-mdn800", None),
    # Real-patient-calibrated metric (d_eff 180, w_hat 7.554) with the w window narrowed
    # to [0.3, 30] so every eval w below sits unclamped. w03to30 is the window-only
    # control; r29film3e4 adds the rank-32 correction refit on that metric, FiLM
    # conditioning on log w, and lr 3e-4 with a cosine schedule. Target epoch with
    # --gibbs-epoch.
    "npe-gibbs-realptcal-w03to30-lofihifi": ("cv-dann-sbi", "exp-gibbs-realptcal-w03to30_nestedsim-lofi_cvdannsbi-bnsf800", None),
    "npe-gibbs-realptcal-r29film3e4-lofihifi": ("cv-dann-sbi", "exp-gibbs-realptcal-r29film3e4_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # Sigma_c = I under the Sun-et-al-matched protocol (lr 3e-4 + cosine, 400 epochs,
    # patience 20). Patience never fired: best val is the final epoch.
    # The nolip family at 400 epochs. "nolip" is sn-ceiling 10, not absent: the loose
    # ceiling, against 2.0 for the constrained arms. Two timestamps exist; 20261111-090855
    # is the complete one, so pass --ckpt-ts.
    "npe-gibbs-400nolip-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-bnsf400-nolip", None),
    # --cond-mode phi: the flow sees only the 180-d statistic the Gibbs posterior is
    # defined on, not the full 809-d observation. The injected noise lives entirely in
    # that subspace, so the discarded complement is a noiseless theta channel the
    # encoder arms can read and this one cannot. Same bounded-nsf, same sn-ceiling 2.0
    # and same metric as bnsf400, so the pair is a one-flag A/B on the conditioning.
    "npe-gibbs-phicond400-lofihifi": ("cv-dann-sbi", "exp-gibbs-baseline_nestedsim-lofi_cvdannsbi-phicond400", None),
    # phi-conditioned to 800 epochs. phicond400 was still improving at its stop, so this
    # locates where the phi information bound actually sits. --sn-ceiling is inert under
    # cond-mode phi (no encoder is built), so the "-c10" in the run name is vestigial and
    # this is architecturally identical to phicond400 -- the real variable is the epochs.
    "npe-gibbs-phicond-c10-lofihifi": ("cv-dann-sbi", "exp-gibbs-phicond-c10_nestedsim-lofi_cvdannsbi-bnsf800", "20261130-173806"),
    # the same, on the hifi_v2-calibrated metric (ell 30.86, d_eff 156). W_TRUTH resolves
    # its w from the checkpoint, so this is tempered at 0.6286 rather than the baseline
    # metric's 1.033 -- which is also the w the matching SMC campaign targets.
    "npe-gibbs-v2realcal-phicond-c10-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-c10_nestedsim-lofi_cvdannsbi-bnsf800", "20261130-173816"),
    # The narrowed-window trio. The window rule is w_hat/10 .. 10*w_hat, which put 69% of
    # arm A's draws and 38% of B's above w_nn = 3.21 -- the temperature at which the
    # injected noise equals the distance to the nearest OTHER sim, so phi still identifies
    # it and the flow can memorise the pair. [0.1, 3] removes that regime and raises the
    # share of draws within 3x of the deployment w from 48% to 65%. Only valid to evaluate
    # for w <= 3; above that these arms extrapolate outside their training window.
    "npe-gibbs-realptcal-phicond-w3-lofihifi": ("cv-dann-sbi", "exp-gibbs-realptcal-phicond-w01to3_nestedsim-lofi_cvdannsbi-bnsf800", "20261201-212028"),
    "npe-gibbs-v2realcal-phicond-w3-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-w01to3_nestedsim-lofi_cvdannsbi-bnsf800", "20261201-212028"),
    "npe-gibbs-v2realcal-phicond-w3-drop01-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-w01to3-drop01_nestedsim-lofi_cvdannsbi-bnsf800", "20261201-212028"),
    # bins 10 -> 20 on the v2realcal (hifi-calibrated) metric, default wide window
    # [0.186, 18.63], so these are directly comparable to phicond-c10, which differs in
    # nothing but --nsf-bins. -film adds the multiplicative w gate; -r29 adds the rank-29
    # Sigma_c refit in that metric's own 156-dim space (NOT the 180-dim realpt rank-32
    # file, which cannot load against a d_eff 156 metric).
    "npe-gibbs-v2realcal-phicond-bins20-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-bins20_nestedsim-lofi_cvdannsbi-bnsf800", "20261204-181209"),
    "npe-gibbs-v2realcal-phicond-bins20-film-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-bins20-film_nestedsim-lofi_cvdannsbi-bnsf800", "20261204-181209"),
    "npe-gibbs-v2realcal-phicond-bins20-film-r29-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-bins20-film-r29_nestedsim-lofi_cvdannsbi-bnsf800", "20261204-181209"),
    # the rank-29 correction ALONE: 10 bins and concat w, i.e. phicond-c10 plus nothing
    # but --correction. Isolates the correction from the bins/FiLM capacity the
    # bins20-film-r29 arm also carries.
    "npe-gibbs-v2realcal-phicond-r29-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-r29_nestedsim-lofi_cvdannsbi-bnsf800", "20261207-111148"),
    # The 3M-sim pair: the same two recipes as phicond-c10 and phicond-r29 (v2realcal
    # metric, 10 bins, concat w, sn-ceiling 10) retrained on 2.985M lofi sims instead of
    # 980k. Both carry epoch0100.. snapshots and are still training, so target an epoch
    # with --gibbs-epoch rather than taking the final weights. Note an epoch is 3x the
    # gradient steps here (5830 batches vs 1914), so epoch-matching these against the
    # 980k runs is not step-matching them.
    "npe-gibbs-v2realcal-phicond-r29-3M-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-r29-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261208-153339"),
    "npe-gibbs-v2realcal-phicond-3M-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261208-153344"),
    # The same two recipes again, but against a metric estimated on the 802 REAL patients
    # (exp-gibbs-baseline bnsf400: ell 26.1327, k_t 44, d_eff 180, w_hat 7.5539) instead
    # of the hifi stand-in. A retrain, not a re-evaluation: under --cond-mode phi the
    # network input IS the M-projection, so cond_dim is 196 here against 172 there and the
    # weights do not transfer. These are the arms whose deployment w (7.5539, or 2.48 if
    # bias-corrected) is finally in their own metric's units. "r32" not "r29": the
    # correction matched to this metric is cor_r29_full_realpt.npz, whose U is (180, 32)
    # -- the filename misstates the rank, the _realpt suffix is what identifies the metric.
    "npe-gibbs-realcal802-phicond-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-realcal802-phicond-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261225-150551"),
    "npe-gibbs-realcal802-phicond-r32-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-realcal802-phicond-r32-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261225-225335"),
    # The realcal802 plain arm with --clean-scalars: waveforms projected and noised in
    # Gibbs space as before, the 5 scalars passed through exactly. Differs from the plain
    # arm in that alone. Motivation: the real-vs-sim residual is largest on the scalars
    # (0.668 vs 0.219), so a metric fitted to it noises them hardest -- and MAP/SV/HR are
    # what make Rap/Ras near-deterministic in the input. HR in particular is a simulator
    # INPUT copied into the observation, not a noisy measurement, so noising it is
    # indefensible on its own terms.
    # cleanscal plus --phi-waves-only: phi keeps its 176 wave coefficients and the 5
    # z-scored scalars are appended raw, so HR reaches the flow for the first time on any
    # phi-conditioned arm. cond_dim 197. Needed because PVR/SVR go through CO = SV*HR.
    "npe-gibbs-realcal802-phiwaves-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-realcal802-phiwaves-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261229-155057"),
    "npe-gibbs-realcal802-phicond-cleanscal-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-realcal802-phicond-cleanscal-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261228-174212"),
    # The no-shape control: isotropic sigma=0.2247 on all 809 coordinates, scalars
    # included, fitted to the same real NN residuals the metric was. Plain NPE, so
    # cond_dim 128 and no w channel.
    # Key is npe-plain-*, not npe-noise-*: the eval dispatches the train_gibbs_npe
    # checkpoint loader on the npe-gibbs/npe-plain prefixes, while npe-noise-* is reserved
    # for the older flat-checkpoint runs from train_joint.py. The RUN directory keeps its
    # exp-npe-noise-iso0225 name, which matches the hifi NPE+noise family.
    "npe-plain-iso0225-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-iso0225-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261228-171924"),
    # The annealed reruns of that same 3M pair: BS 2048, lr 4e-4 with cosine decay over
    # 300 epochs, matching the plain-NPE arms' recipe. Both ended converged (since_best
    # 3 and 7, best_val at ep297/ep293), so ep300 and best_val are the same network to
    # within noise; score at --gibbs-epoch 300. val_nll is NOT the readout here -- the
    # Gibbs noise floors the likelihood near 34.5, so these sit at 33.21 and 34.70
    # regardless of posterior quality.
    "npe-gibbs-v2realcal-phicond-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261216-100440"),
    "npe-gibbs-v2realcal-phicond-r29-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-r29-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261216-100440"),
    # The capacity probe: the cos300 plain recipe with --nsf-hidden 512 instead of 256,
    # i.e. 12.11M flow parameters against 3.96M at the true cond_dim of 172. Its only
    # honest comparator is the cos300 plain arm -- same data, epochs, lr schedule and w.
    "npe-gibbs-v2realcal-phicond-3M-h512-cos300-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-3M-h512-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261216-180130"),
    # The phi-CNN pair: identical to the phicond-3M runs above except that phi is passed
    # through a 1-D CNN over its basis-coefficient axis instead of going to the
    # conditioner raw. Still inside the phi subspace, so unlike --cond-mode encoder they
    # cannot read the noiseless complement. Both ran the full 800 epochs.
    "npe-gibbs-v2realcal-phicnn-r29-3M-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicnn-r29-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261210-112754"),
    "npe-gibbs-v2realcal-phicnn-3M-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicnn-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261210-112854"),
    # Batch-scaling control: phicond-c10's recipe at 980k sims with only --batch-size
    # 2048 and --lr 4e-4 changed (linear lr scaling off BS 512 / 1e-4). Reached ep800 in
    # 6.9h against 19.6h, so the question this answers is whether the posterior survives
    # the speedup -- its own val_nll plateaued early (best 34.418 @ ep554 vs 34.335 @
    # ep793 for BS 512), which is a weaker signal than the posterior score.
    "npe-gibbs-v2realcal-phicond-c10-bs2048-lofihifi": ("cv-dann-sbi", "exp-gibbs-v2realcal-phicond-c10-bs2048_nestedsim-lofi_cvdannsbi-bnsf800", "20261208-160914"),
    "npe-gibbs-realptcal-lr3e4cos400-lofihifi": ("cv-dann-sbi", "exp-gibbs-realptcal-lr3e4cos400_nestedsim-lofi_cvdannsbi-bnsf400", None),
    # rank-32 Sigma_c (cor_r29_full_realpt, unprojected, refit at d_eff 180) on the
    # real-patient metric with the wide window: the one-variable test of the correction.
    "npe-gibbs-realptcal-r32wide-lofihifi": ("cv-dann-sbi", "exp-gibbs-realptcal-r32wide_nestedsim-lofi_cvdannsbi-bnsf800", None),
    # The 3M plain-NPE ablation pair: same bounded-NSF head, same Lipschitz encoder
    # (sn_ceiling 10), same 2.985M sims, BS 2048, lr 4e-4 -- differing only in the
    # observation noise (none vs per-case 6.08 dB on the waves). Both diverged
    # irrecoverably mid-run (clean at ep241, 6 dB at ep280), so these point at best_val
    # rather than a round epoch: ep237 and ep275 respectively. The timestamp matters for
    # the 6 dB arm -- its later checkpoint dirs are post-divergence resumes whose
    # best_val is a collapsed network, and resolve_gibbs_ckpt would take the last.
    # The checkpoint_ts carries a "/best_val" suffix: it is joined under checkpoints/, so
    # a relative subpath selects the best-val snapshot without a new flag.
    "npe-plain-clean-3M-lofihifi": ("cv-dann-sbi", "exp-npe-clean-enc-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261214-112632/best_val"),
    "npe-plain-6db-3M-lofihifi": ("cv-dann-sbi", "exp-npe-noise-6db-3M_nestedsim-lofi_cvdannsbi-bnsf800", "20261215-002636/best_val"),
    # The annealed reruns of the same two recipes: cosine lr over 300 epochs, which ends
    # converged (val moves ~0.004/epoch over the last five) instead of leaving its basin.
    # Both pass the constant-lr arms' pre-divergence best, so these are the checkpoints the
    # roster carries; the two above are kept so the annealing comparison stays scoreable.
    # The 6 dB arm's first checkpoint dir holds only an ep40 snapshot from a CUDA fault the
    # supervisor resumed through, so its timestamp is pinned here too.
    "npe-plain-clean-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-clean-enc-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261215-114713/best_val"),
    "npe-plain-6db-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-6db-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261215-125233/best_val"),
    # The noise ladder's third rung, same cos300 recipe: 3 dB, i.e. ~2x the 6.08 dB arm's
    # noise POWER and ~1.4x its amplitude (sd scales as 10^(-SNR/20)). Ended converged with best_val at ep300 itself
    # (since_best 0), so best_val and the final weights are the same network. Note val
    # NLL rises with noise across this ladder (-15.67 clean, 3.21 at 6 dB, 5.92 at 3 dB)
    # purely because noisier data has higher entropy -- it is not a quality ordering.
    "npe-plain-3db-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-3db-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261216-101147/best_val"),
    # The ladder's fourth rung on the low side of the fitted value: 11 dB, ~0.45x the
    # 6.08 dB amplitude. This is the matched-recipe partner of the old 980k/800ep 11 dB
    # baseline, whose score could not be compared against the 6.08 dB arm without also
    # changing the data scale. Converged with best_val at ep300.
    "npe-plain-11db-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-11db-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261216-180213/best_val"),
    # 16 dB: the ladder's mildest rung, probing the low-noise side of the 11 dB optimum.
    "npe-plain-16db-3M-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-16db-3M-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261217-145849/best_val"),
    # The 980k partners of the three plain-NPE roster arms, for the data-scale pairs in
    # method_roster.COMPARE. Architecture-matched to their 3M partners (each prints the
    # same "encoder cond_dim=128 (E 128 + phi 0 + w 0) [plain NPE, ...]" line); the only
    # flags that differ are --n-sims and --sim-data-root. The pre-existing 980k 11 dB
    # arm is NOT these: it came from train_joint.py with a MAF-5 head.
    "npe-plain-clean-980k-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-clean-enc-980k-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261217-165321/best_val"),
    "npe-plain-6db-980k-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-6db-980k-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261217-210737/best_val"),
    "npe-plain-11db-980k-cos300-lofihifi": ("cv-dann-sbi", "exp-npe-noise-11db-980k-cos300_nestedsim-lofi_cvdannsbi-bnsf300", "20261218-010738/best_val"),
}

# Per-level Gibbs tolerance, truth-anchored: one lofi simulation at the known theta, so
# w = d_eff / mean ||x - f(theta_true)||^2_M needs no estimator and no bank.
#
# Keyed by the METRIC as well as the level. w is defined by E||r||^2_M = d_eff/w, so both
# sides move with M and the same observation has a different w under a different metric.
# The baseline row's original comment already said "metric frozen at ell=26.1327,
# d_eff=180", but the lookup was keyed on the level alone, so every hifi-calibrated arm
# was silently tempered at the baseline metric's numbers -- out by ~1.6x for the
# v2realcal metric. Unknown metrics now raise instead of defaulting.
#
# lofi_test is NOT truth-anchored: its observations are clean f(theta), so there is no
# misspecification to anchor against and any w is a legitimate conditioning value. The
# entry is a convention -- the w the flow was trained around (that metric's w_hat) --
# and is the one number here that is chosen rather than measured.
W_LOFI = 7.5539

W_TRUTH = {
    # (round(ell, 4), d_eff) -> {level: w}
    # baseline / real-patient metric. 499/500 calibration draws per level (2026-11-16).
    # A later 300-case rerun off the test manifest gave 0.981 and 0.665; the gap is
    # sample noise on a heavy-tailed mean (248 vs median 34), not a correction, so the
    # larger original calibration is kept.
    (26.1327, 180): {"lofi_test": W_LOFI, "hifi_v2_test": 1.033, "hifi_v2strong_test": 0.565},
    # v2realcal / hifi_v2-calibrated metric. w_truth_anchored.py, 300 cases, 0 failed.
    (30.8602, 156): {"lofi_test": 1.8626, "hifi_v2_test": 0.6286, "hifi_v2strong_test": 0.4307},
}

# Route A has no Gibbs metric of its own, so its beta mapping stays on the baseline row.
W_PER_SET = W_TRUTH[(26.1327, 180)]


def w_truth_for(set_name, ckpt_dir):
    """Truth-anchored w for this level under the metric the checkpoint carries."""
    meta = json.load(open(Path(ckpt_dir) / "gibbs_metric.json"))
    key = (round(float(meta["ell"]), 4), int(meta["d_eff"]))
    if key not in W_TRUTH:
        raise SystemExit(
            f"no truth-anchored w table for metric (ell={key[0]}, d_eff={key[1]}) from "
            f"{ckpt_dir}.\nMeasure it with w_truth_anchored.py and add a row to W_TRUTH, "
            f"or pass --gibbs-w explicitly. Falling back to another metric's w would "
            f"temper against a quantity measured in different units.")
    return W_TRUTH[key][set_name]

# Route A's beta is the exponent on the same low-fidelity likelihood that w scales, so the
# two tempering knobs map onto each other as beta = w / W_LOFI: at w = W_LOFI the Gibbs
# posterior IS the lofi likelihood's posterior, i.e. beta = 1. Clipped to the beta grid the
# MDN was amortised over (0.1 to 1.5) -- v2strong's 0.0748 falls below it, so that level is
# evaluated at the grid edge rather than extrapolated, and the clip is reported.
BETA_GRID_LO, BETA_GRID_HI = 0.1, 1.5


def clamp_w_to_window(w, ckpt_dir):
    """Hold w inside the log-w range the run was actually trained over.

    WEmbed standardises log w to [-1, 1] across that range; outside it the embedding is
    extrapolating, which is not a meaningful conditioning value. Returns (w_used, w_asked).
    """
    meta = json.load(open(Path(ckpt_dir) / "gibbs_metric.json"))
    lo, hi = meta.get("w_log_range", [-np.inf, np.inf])
    return float(np.exp(np.clip(np.log(w), lo, hi))), float(w)


def beta_for_set(set_name):
    b = W_PER_SET[set_name] / W_LOFI
    return float(np.clip(b, BETA_GRID_LO, BETA_GRID_HI)), b
WAVES = ["Prv", "Pra", "Pvp", "Pap"]


def load_prior_bounds_nestedsim(keys):
    sys.path.insert(0, str(HOME / "projects/nested-sim"))
    from nested_sim.params import THETA_BOUNDS, to_binary_names  # noqa: E402
    bin_bounds = to_binary_names(THETA_BOUNDS)
    lo_t = torch.tensor([bin_bounds[k][0] for k in keys], dtype=torch.float32)
    hi_t = torch.tensor([bin_bounds[k][1] for k in keys], dtype=torch.float32)
    return lo_t, hi_t


def load_log_dims(keys):
    """Indices of the log-uniform prior dimensions, in PARAM_KEYS_INFER order."""
    sys.path.insert(0, str(HOME / "projects/nested-sim"))
    from nested_sim.params import LOG_SAMPLED, to_binary_names  # noqa: E402
    names = set(to_binary_names({k: 0 for k in LOG_SAMPLED}))
    return sorted(keys.index(k) for k in names)


def to_unit_unclamped(phys, lo, hi, log_mask):
    """Prior box -> unit cube, logs on the log-uniform dims, WITHOUT clamping to [0,1].

    An unbounded flow can place a draw anywhere, including at a non-positive value on a
    log dimension; those are floored at a tiny positive number so the log is finite, and
    land far below 0 in unit coordinates, where the caller's own winsorisation handles
    them. In-box draws are unaffected.
    """
    x = np.where(log_mask, np.log(np.clip(phys, 1e-30, None)), phys)
    lo2 = np.where(log_mask, np.log(lo), lo)
    hi2 = np.where(log_mask, np.log(hi), hi)
    return (x - lo2) / (hi2 - lo2)


def build_patients(set_name, n, stats, seed, indices=None):
    """Test sims as eval_common-style patient dicts (x_avg, gt) -- same shape as
    eval_pretrained.py's build_patients, just factored out here to avoid importing
    that script (whose METHODS dict points at the other models' repos/runs)."""
    w, p = stats["waves"], stats["parameters"]
    wave_mean = torch.tensor([w[k]["mean"] for k in WAVES], dtype=torch.float32).unsqueeze(1)
    wave_std = torch.tensor([w[k]["std"] for k in WAVES], dtype=torch.float32).unsqueeze(1)
    pas_mean, pas_std = w["Pas"]["mean"], w["Pas"]["std"] + 1e-8
    vlv_std = w["Vlv"]["std"] + 1e-8
    hr_mean, hr_std = p["HR"]["mean"], p["HR"]["std"] + 1e-8
    man = json.load(open(DATA / set_name / "manifest.json"))["index"]
    if indices is None:
        pick = sorted(np.random.default_rng(seed).choice(len(man), n, replace=False))
    else:
        # Manifest positions, not seeds: the SMC runs record the position they were
        # launched on, and n/seed are ignored so the case set is exactly reproducible.
        pick = sorted(indices)
        if max(pick) >= len(man):
            raise SystemExit(f'--indices: {max(pick)} past end of {set_name} manifest '
                             f'({len(man)} entries)')
    patients, files = [], {}
    for i in pick:
        e = man[i]
        if e["file"] not in files:
            files[e["file"]] = h5py.File(DATA / set_name / e["file"], "r")
        g = files[e["file"]][e["group"]]
        waves = np.stack([g[f"waves/{k}"][:].astype(np.float32) for k in WAVES])
        wt = (torch.from_numpy(waves) - wave_mean) / (wave_std + 1e-8)
        s = {k: float(g[f"summaries/{k}"][()]) for k in ("map", "sbp", "dbp", "sv")}
        hr = float(g["parameters/HR"][()])
        sc = torch.tensor([(s["map"] - pas_mean) / pas_std, (s["sbp"] - pas_mean) / pas_std,
                           (s["dbp"] - pas_mean) / pas_std, s["sv"] / vlv_std, (hr - hr_mean) / hr_std],
                          dtype=torch.float32)
        gt = {k: float(g[f"parameters/{k}"][()]) for k in g["parameters"].keys()}
        patients.append(dict(file=f"{set_name}:{e['seed']}", x_avg=torch.cat([wt.reshape(-1), sc]), gt=gt,
                             seed=e["seed"]))
    for f in files.values():
        f.close()
    return patients


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--sets", default="lofi_test,hifi_v2_test,hifi_v2strong_test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gibbs-w", type=float, default=None,
                    help="force one w for every set, overriding the per-level calibrated "
                         "W_PER_SET; use to reproduce an older single-w run")
    ap.add_argument("--routeA-beta", type=float, default=None,
                    help="force one beta for every set, overriding beta = w/W_LOFI")
    ap.add_argument("--indices", default=None,
                    help="comma-separated manifest positions to evaluate instead of a\n"
                         "random --n subsample, for case-matched comparison against the\n"
                         "SMC reference runs; --n and --seed are then ignored")
    ap.add_argument("--ckpt-ts", default=None,
                    help="override the METHODS entry's checkpoint_ts, e.g. "
                         "20261019-121007_calib_ep100, to evaluate a periodic SPIN/NPE "
                         "snapshot instead of the final weights. Gibbs runs use "
                         "--gibbs-epoch instead.")
    ap.add_argument("--gibbs-epoch", type=int, default=None,
                    help="evaluate a periodic checkpoint (e.g. 400) instead of the final "
                         "weights; the epoch subdir carries its own metric and w_embed")
    ap.add_argument("--percase-w", default=None,
                    help="npz from percase_w.py: temper each case by its own "
                         "w_i = d_eff/||r_i||^2 (theta-paired). Gibbs runs use w_i "
                         "clamped to their own training window; Route A uses "
                         "beta_i = w_i/W_LOFI clipped to the amortised grid. Only the "
                         "hifi sets carry a residual, so lofi_test keeps its scalar w.")
    ap.add_argument("--marginalise-w", type=int, default=0, metavar="K",
                    help="instead of plugging in each case's w, draw K values from its "
                         "Gamma(q/2, rate) posterior and pool the samples, which "
                         "marginalises over w. Needs a <level>_rate field in the "
                         "--percase-w npz. 0 = plug in the point estimate.")
    ap.add_argument("--tag", default=None,
                    help="write under <method>__<tag> instead of <method>, so a swept "
                         "w or beta does not overwrite the calibrated run")
    a = ap.parse_args()
    idx_list = ([int(v) for v in a.indices.split(',') if v.strip() != '']
                if a.indices else None)

    repo, run, ckpt = METHODS[a.method]
    if a.ckpt_ts:
        ckpt = a.ckpt_ts
    # the posterior draws are Monte Carlo, so without this a re-run perturbs every
    # reported number by sampling noise alone
    torch.manual_seed(a.seed)
    sys.path.insert(0, str(HOME / "results" / repo / "scripts"))
    import eval_common as ec  # noqa: E402  (the repo's own eval helpers)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = ec.load_stats(STATS_PATH)
    keys = list(ec.PARAM_KEYS_INFER)
    lo_t, hi_t = load_prior_bounds_nestedsim(keys)

    pcw = pcw_rate = None
    if a.percase_w:
        d = np.load(a.percase_w)
        pcw = {k: d[k] for k in d.files if k.endswith("_test")}
        pcw_rate = {k[:-5]: d[k] for k in d.files if k.endswith("_test_rate")}
        q_dof = int(d["q"]) if "q" in d.files else int(d["d_eff"])
        # the table's w values live in ITS metric's units, same as W_TRUTH's
        pcw_deff = int(d["d_eff"]) if "d_eff" in d.files else None
        print(f"  per-case w from {a.percase_w}: "
              + ", ".join(f"{k} n={len(v)} median {np.median(v):.3f}"
                          for k, v in pcw.items()))
        if a.marginalise_w:
            if not pcw_rate:
                raise SystemExit("--marginalise-w needs <level>_rate in the npz")
            print(f"  marginalising over w: {a.marginalise_w} Gamma({q_dof/2:g}, rate) "
                  f"draws per case (rel. spread {np.sqrt(2/q_dof):.1%})")

    if a.method.startswith(("npe-gibbs", "npe-plain")):
        import eval_gibbs_sweep as eg  # noqa: E402
        # w_embed.pt pickles whichever conditioner the run used, from train_gibbs_npe's
        # __main__: WEmbed for --w-cond concat, WFiLM for --w-cond film.
        # PhiCNN joins them for --phi-encoder runs: phi_encoder.pt is a whole pickled
        # module, so its class has to resolve under __main__ here the same way.
        from train_gibbs_npe import WEmbed, WFiLM, PhiCNN  # noqa: E402
        for _c in (WEmbed, WFiLM, PhiCNN):
            setattr(sys.modules["__main__"], _c.__name__, _c)
        # --flow-arch mdn pickles WPassthrough as its w_embed and a ConditionalMDN as its
        # flow, both from train_gibbs_npe's __main__, so both names must resolve here too
        from mdn_flow import WPassthrough, ConditionalMDN, ResBlock  # noqa: E402
        for _c in (WPassthrough, ConditionalMDN, ResBlock):
            setattr(sys.modules["__main__"], _c.__name__, _c)
        # --ckpt-ts has to be honoured here too, not just on the SPIN paths: a run with
        # relaunches holds the same epoch under several timestamps, only one of which is
        # the completed trajectory, and resolve_gibbs_ckpt returns the LAST of them.
        if ckpt:
            gibbs_ckpt = eg.OUTPUTS_ROOT / run / "checkpoints" / ckpt
            if not gibbs_ckpt.is_dir():
                raise SystemExit(f"--ckpt-ts: no such directory {gibbs_ckpt}")
        else:
            gibbs_ckpt = eg.resolve_gibbs_ckpt(run, a.gibbs_epoch)
        if a.gibbs_epoch:
            gibbs_ckpt = gibbs_ckpt / f"epoch{a.gibbs_epoch:04d}"
            if not (gibbs_ckpt / "flow_net.pt").exists():
                raise SystemExit(f"no flow_net.pt under {gibbs_ckpt}")
        print(f"  gibbs ckpt {gibbs_ckpt}")
        enc, flow, wemb, _, _ = eg.load_gibbs_models(gibbs_ckpt, device)
        if pcw is not None and pcw_deff is not None:
            ck_deff = int(json.load(open(gibbs_ckpt / "gibbs_metric.json"))["d_eff"])
            if pcw_deff != ck_deff:
                raise SystemExit(
                    f"--percase-w table was built at d_eff={pcw_deff} but this run's "
                    f"metric has d_eff={ck_deff}. Per-case w is in its own metric's "
                    f"units (w is defined by E||r||^2_M = d_eff/w), so the two are not "
                    f"interchangeable -- rebuild the table under this metric.")
        plain = bool(json.load(open(gibbs_ckpt / "gibbs_metric.json")).get("plain_npe"))
        w_for = lambda s_: clamp_w_to_window(  # noqa: E731
            a.gibbs_w if a.gibbs_w else w_truth_for(s_, gibbs_ckpt), gibbs_ckpt)

        def logw_for(s_):
            if plain:
                return 0.0
            if pcw is None or s_ not in pcw:
                return np.log(w_for(s_)[0])
            if a.marginalise_w and s_ in pcw_rate:
                rng = np.random.default_rng(a.seed)
                w = rng.gamma(q_dof / 2.0, 1.0 / pcw_rate[s_][:, None],
                              size=(len(pcw[s_]), a.marginalise_w))
            else:
                w = np.asarray(pcw[s_])[:, None]
            cl = np.vectorize(lambda v: clamp_w_to_window(float(v), gibbs_ckpt)[0])
            return np.log(cl(w))

        infer = lambda pats, s_: eg.run_posterior_inference_w(  # noqa: E731
            enc, flow, wemb, torch.stack([p["x_avg"] for p in pats]),
            logw_for(s_), lo_t, hi_t, a.n_samples, device)
    elif a.method.startswith("sun-routeA"):
        import routeA_infer as ra  # noqa: E402
        mdn, nth, nx, tf_unit, ra_meta = ra.load_routeA(run, device)
        print(f"  routeA mdn {ra_meta['ckpt_dir']} best_val {ra_meta['best_val']}")
        def beta_arg(s_):
            if pcw is not None and s_ in pcw:
                return np.clip(np.asarray(pcw[s_]) / W_LOFI, BETA_GRID_LO, BETA_GRID_HI)
            return a.routeA_beta if a.routeA_beta else beta_for_set(s_)[0]

        infer = lambda pats, s_: ra.run_posterior_inference_routeA(  # noqa: E731
            mdn, nth, nx, tf_unit, pats, beta_arg(s_), a.n_samples, device)
    elif repo == "cv-dann-sbi":
        m = ec.load_models(run, device)
        infer = lambda pats, s_: ec.run_posterior_inference(  # noqa: E731
            m["encoder"], m["flow_net"], pats, lo_t, hi_t, a.n_samples, device)
    elif a.method == "spin-singleflow-lofihifi":
        # exp/wdgrl-grl single shared-encoder+flow arch -- plain v1/v2-style
        # checkpoints (encoder/flow_net/G_rs/G_sr flat under checkpoints/<ts>/),
        # loaded with cv-sbi-spin's own eval_common (not eval_common_v3).
        m = ec.load_models(run, device, checkpoint_ts=ckpt)
        infer = lambda pats, s_: ec.run_posterior_inference(  # noqa: E731
            m["encoder"], m["flow_net"], m["G_rs"], m["apply_G"], pats, lo_t, hi_t, a.n_samples, device)
    else:
        import eval_common_v3 as ec3  # noqa: E402
        m = ec3.load_models(run, device, checkpoint_ts=ckpt)
        if a.method.startswith("spin-pathD"):
            infer = lambda pats, s_: ec3.run_posterior_inference_sr_direct(  # noqa: E731
                m["encoder_real"], m["flow_real"], m["G_sr"], m["apply_G"], pats, lo_t, hi_t, a.n_samples, device)
        else:
            infer = lambda pats, s_: ec.run_posterior_inference(  # noqa: E731
                m["encoder"], m["flow_net"], m["G_rs"], m["apply_G"], pats, lo_t, hi_t, a.n_samples, device)
    print(f"{a.method}: {run} ckpt={ckpt} stats={STATS_PATH} device={device}", flush=True)

    lo, hi = lo_t.numpy().astype(np.float64), hi_t.numpy().astype(np.float64)
    prior_var = (hi - lo) ** 2 / 12.0
    log_mask = np.zeros(len(keys), dtype=bool)
    log_mask[load_log_dims(keys)] = True
    out_name = a.method if not a.tag else f"{a.method}__{a.tag}"

    for set_name in a.sets.split(","):
        setting = {}
        percase = pcw is not None and set_name in pcw
        if a.method.startswith("npe-gibbs"):
            if percase:
                lw = logw_for(set_name)
                setting["w"] = ("per-case marginalised" if a.marginalise_w
                                else "per-case")
                setting["w_median"] = float(np.exp(np.median(lw)))
                setting["w_draws"] = int(lw.shape[1]) if lw.ndim == 2 else 1
                # compare with a tolerance: clamp_w_to_window round-trips through
                # log/exp, so an exact != fires on almost every in-window value
                setting["w_clamped_frac"] = float(np.mean(
                    [not np.isclose(clamp_w_to_window(float(v), gibbs_ckpt)[0],
                                    float(v), rtol=1e-9)
                     for v in pcw[set_name]]))
            else:
                wu, wa = w_for(set_name)
                setting["w"] = wu
                setting["w_unclamped"] = wa
        if a.method.startswith("sun-routeA"):
            if percase:
                b = beta_arg(set_name)
                setting["beta"] = "per-case"
                setting["beta_median"] = float(np.median(b))
                raw = np.asarray(pcw[set_name]) / W_LOFI
                setting["beta_clipped_frac"] = float(np.mean(
                    (raw < BETA_GRID_LO) | (raw > BETA_GRID_HI)))
            else:
                bc, braw = beta_for_set(set_name)
                setting["beta"] = float(a.routeA_beta if a.routeA_beta else bc)
                setting["beta_unclipped"] = float(braw)
        pats = build_patients(set_name, a.n, stats, a.seed, idx_list)
        _, samples, accept = infer(pats, set_name)  # (N, n_samples, 24), physical units
        post_mean, post_std = samples.mean(1), samples.std(1)
        true = np.array([[pat["gt"][k] for k in keys] for pat in pats])
        out = {"param_keys": np.array(keys), "seeds": np.array([pat["seed"] for pat in pats]),
               "true": true, "post_mean": post_mean, "post_std": post_std, "accept_rate": accept,
               "setting": np.array(json.dumps(setting))}
        for j, k in enumerate(keys):
            ok = post_std[:, j] > 0
            out[f"{k}_z"] = (post_mean[ok, j] - true[ok, j]) / post_std[ok, j]
            out[f"{k}_shrinkage"] = 1.0 - post_std[ok, j] ** 2 / prior_var[j]

        # Proper scores, in unit-cube coordinates so the 24 parameters are commensurate.
        # The forward map here is deliberately NOT BoxToUnit.forward, which clamps to
        # [eps, 1-eps] and would collapse every out-of-box draw onto the boundary --
        # that mask is exactly what the rejection rate is about, so it has to survive.
        u = to_unit_unclamped(samples, lo, hi, log_mask)
        u_true = to_unit_unclamped(true[:, None, :], lo, hi, log_mask)[:, 0, :]
        in_box = ((u >= 0.0) & (u <= 1.0)).all(axis=2)
        sc = ps.score_set(np.clip(u, -5.0, 6.0), u_true, in_box)
        for j, k in enumerate(keys):
            for nm in ("crps_box", "crps_raw", "is_box", "is_raw", "width_box", "cov_box",
                       "crps_prior", "is_prior"):
                out[f"{k}_{nm}"] = sc[nm][:, j]
        out["n_degenerate"] = sc["n_degenerate"]

        d = OUT / out_name / set_name
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "zscore_shrinkage_data.npz", **out)
        summary = {k: (float(np.median(out[f"{k}_z"])), float(np.mean(np.abs(out[f"{k}_z"]) > 2)))
                   for k in ("Rap", "Ras", "Cas", "Eap", "Emax_LV", "Vs")}
        skill = 1.0 - np.nanmean(sc["crps_box"]) / np.nanmean(sc["crps_prior"])
        skill_is = 1.0 - np.nanmean(sc["is_box"]) / np.nanmean(sc["is_prior"])
        print(f"  {set_name}: n={len(pats)} {setting} accept median {np.median(accept):.3f} "
              f"degenerate {int(sc['n_degenerate'])} | CRPS {np.nanmean(sc['crps_box']):.4f} "
              f"(skill {skill:+.3f})  IS95 {np.nanmean(sc['is_box']):.4f} (skill {skill_is:+.3f})  "
              f"cov95 {np.nanmean(sc['cov_box']):.3f}  width95 {np.nanmean(sc['width_box']):.4f}",
              flush=True)
        print(f"    median z, frac|z|>2: "
              + ", ".join(f"{k} {v[0]:+.2f}/{v[1]:.0%}" for k, v in summary.items()), flush=True)


if __name__ == "__main__":
    main()
