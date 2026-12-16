# Certified Local Refinement of Neural Abstractions

Code, trained networks and result files for the AAAI-27 paper *Certified Local Refinement of Neural
Abstractions* (El Houssine Bakhori, Sadek Belamfedel Alaoui, Yassine Kali, Adnane Saoud).

Paper with the technical appendix: https://arxiv.org/abs/2612.25113

A neural abstraction is a ReLU network with a certified bound on its approximation error. The domain
is covered by boxes, each with its own certified bound. This code lowers the bound on a selected
region R with a bottleneck adapter added to the frozen network. A mixed-integer separation oracle
proves the correction exactly zero outside R, so only the boxes that intersect R are re-certified and
every other box keeps its certificate.

## Contents

```
numerical/
  models/          frozen ReLU network, bottleneck adapter, unfolding into a plain ReLU network (Lemma 1)
  refinement/      locality set, MILP separation oracle, projected training, floors, local_refine
  certification/   box certificate and footprint re-certification
  systems/         benchmark vector fields and domains
  experiments/     one script per reported experiment
  analysis/        figure scripts
  tests/           unit tests
  paths.py         location of the result files
results/           trained networks (ONNX) and every result file behind the paper's numbers
```

## Installation

Python 3.10 with the versions pinned in `requirements.txt`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Linear and mixed-integer programs go through SciPy to HiGHS. The locality projection uses OSQP.

### Certifier (only to re-run certification)

Certified bounds come from the certifier of Mathiesen et al. (2026), *Certified Neural
Approximations of Nonlinear Dynamics* (SAIV 2026), package `certified_neural_approximations`
version 0.1.0, with Marabou through `maraboupy` 2.0.0. It is third-party code and is not included
here. Install it from its repository, https://github.com/Zinoex/certified-neural-approximations, following its instructions, then:

```bash
pip install maraboupy==2.0.0
```

## Two ways to use the code

Run every command from the repository root.

**Replay.** Every figure regenerates from the stored files in `results/` in seconds, without the
certifier:

```bash
python -m numerical.analysis.fig_main            # Figure 1
```

**Re-run.** The experiments retrain, re-certify and rewrite the result files. Every experiment script
except `b4_curvature.py` needs the certifier package, which also provides the benchmark fields. The
scripts write to `results/`, so set `CNA_RESULTS=/some/other/folder` to keep the stored files intact.

## Where each number comes from

Scripts are in `numerical/experiments/` unless stated otherwise.

| Paper | Script |
|---|---|
| Figure 1 | `analysis/fig_main.py` |
| Section 6.1, single region (0.822 to 0.316, 1,893 queries) | `exp1_data.py`, then `exp1_certify.py` |
| Section 6.1, seeds; Table D.2 | `b7_seeds.py`, then `b7_corner.py` |
| Section 6.1, worst-first loop; Table D.1 | `exp2_minimax.py`, `exp2_final.py` |
| Floor map; Table D.5 | `exp2_floormap.py` |
| Table 1, baselines | `exp5_baselines.py` |
| Table 1, certifier-only row; Table D.3 | `c1_slack.py` |
| Table 1, penalised row; Table D.7 | `c2_penalised.py` |
| Price of locality; Table D.4 | `b1_capacity.py`, `b1_capacity_warm.py`, `b2_interior.py` |
| Curvature floor; Table D.6 | `b4_curvature.py` |
| Table 2 and Table D.9, finer grids | `r1_grid_sweep.py` |
| Construction time; Table D.8 | `r1_construction_time.py` |
| Network size; Table D.10 | `d6_netsize.py` |
| Section 6.3, input dimension; Table D.11 | `exp3_train.py`, `exp3_run.py`, `exp3_lazy.py` |
| Enrichment; Table D.12 | `a2_reach_gap.py` (Van der Pol), `d4_enrichment_suite.py` |
| Table 3, other systems, and the interior region | `exp4_breadth.py` |
| Section 6.4, SteamGovernor loop; Table D.13 | `d5_loop3d.py` |
| Corollary A.2, strict footprint | `d1_reduced_footprint.py` |
| Remark B.1, locality re-proved on the output | `d2_locality_verify.py` |

Helpers: `exp3_crown.py`, `exp3_validate.py` and `exp3_enclosure.py` give the bound-propagation and
enumeration baselines of `exp3_run.py`. `provenance.py` records the environment and the settings
stored in `results/experiment_provenance.json`.

The other scripts in `analysis/` draw additional views of the same results (loop panels and
staircase, correctable fraction against dimension, per-system maps, baseline regression, linear-region
tiling, SteamGovernor loop).

Example:

```bash
python -u -m numerical.experiments.r1_grid_sweep --workers 6 --grids 6 24 48
python -u -m numerical.experiments.r1_construction_time --threads 1
```

## What reproduces exactly

Certification returns the same per-box bounds on repeated runs, so every certified number
reproduces. The number of certifier queries varies by a few tenths of a percent between runs on the
same network (15,711, 15,703 and 15,767 in three runs), so query counts indicate cost and are not
exact. Wall-clock times depend on the machine and on its load. The paper's times come from an Intel
Core Ultra 7 155H, on one core unless stated otherwise.

Adapter training is the only source of variation in the certified numbers. A run keeps the best of
its restarts, scored after projection and initialised at zero correction, and a restart whose
locality the oracle proved always wins. If no restart is proved within the round cap, the run
returns a zero correction. Restart initialisations use the seeds `seed, seed+1, ...`, so the seeds
of a sweep must be spaced by at least the number of restarts (`b7_seeds.py` uses 0, 10 and 20).

## Tests

```bash
python -m pytest numerical/tests -q
```

The tests check the separation oracle against brute force on small networks, the locality projection
against its optimality conditions, the floors, the training, and the unfolding of the corrected
network against a direct evaluation. They do not need the certifier.

## Citation

```bibtex
@inproceedings{bakhori2027certified,
  title     = {Certified Local Refinement of Neural Abstractions},
  author    = {Bakhori, El Houssine and Belamfedel Alaoui, Sadek and Kali, Yassine and Saoud, Adnane},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`. The certifier of Mathiesen et al. and Marabou keep their own licenses.
