# CreepPINN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25379377.svg)](https://doi.org/10.5281/zenodo.25379377)

Code and synthetic-field generator for the manuscript
*Borehole inclinometer displacement field reconstruction using a creep-constrained neural network: a case study in Ningming, China* (Environmental Earth Sciences, under review).

CreepPINN learns a continuous displacement field u(z, t) from sparse inclinometer readings. A parameter branch outputs depth-dependent coefficients of the Burgers-type curve
u = A + C [r t + 1 − exp(−D t)], and the misfit between the network and this curve is added to the loss.
Velocity, acceleration and depth gradient come from automatic differentiation of the same field.

## Contents

```
src/
  pinn_creep.py          MLP and data-only baseline network
  pinn_creep_v2.py       CreepPINN (displacement net 6x64 tanh, parameter net 3x32 tanh)
  train_v2.py            training protocol (Adam 1e-3, 15000 epochs, curriculum, 5000 LHS collocation points)
  data_io.py             loaders for sampling layouts and field readings
  revision/
    synthetic.py           synthetic-field generator, scenarios S1-S5, noise model
    baselines.py           FD, Savitzky-Golay, smoothing spline, layer-wise Eq. 6 fit
    run_dataonly_syn.py    constrained vs data-only networks on S1-S5 (Table 1)
    synthetic_baselines.py conventional methods on S1-S5 at observation points (Table 1)
    run_smallB.py          shear-band centre/width experiments (small-type-B)
    eval_smallB.py         inter-sensor gradient evaluation incl. PCHIP and six-parameter oracle
    run_ceemdan.py         CEEMDAN preprocessing comparison
    run_experiments.py     field experiments: main model, ablation, weight sensitivity, hold-out
    analyze_runs.py        field summaries and gradient-peak consistency check
    field_denoise.py       field derivative fluctuation metrics
data/
  layouts/ZK{2,3,4}_layout.csv   depths and reading dates of the three boreholes (no displacement values)
  field/                          place field readings here (not distributed, see below)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Results in the paper were produced on CPU with the versions pinned in `requirements.txt`.
Seeds are fixed, but small numerical differences across platforms and library versions are possible.

## Reproducing the synthetic experiments

The synthetic fields use the depth layout, dates and missing-reading pattern of the field boreholes, which are provided in `data/layouts/`. No field displacement data are needed.

```bash
cd src
python revision/run_dataonly_syn.py 4 S1,S2,S3,S4,S5      # networks, 3 seeds x 2 models x 5 scenarios
python revision/synthetic_baselines.py S1,S2,S3,S4,S5     # FD / SG / spline / Eq. 6, collects network results
python revision/run_smallB.py 4 && python revision/eval_smallB.py
python revision/run_ceemdan.py 4 syn
```

Outputs are written to `results/revision/`. One training run takes about 3 min on 2 CPU threads.
Set `REV_EPOCHS=500` for a quick smoke test.

Using the generator directly:

```python
from data_io import load_layout
from revision.synthetic import make_synthetic, true_fields, SCENARIOS
df, meta = make_synthetic(load_layout('ZK2'), 'S5', seed=0)   # noisy 'disp' plus true_u, true_v, true_a, true_eps
```

Each scenario is a sum of smooth-step shear bands, each with a Burgers-type time function, optionally plus non-Burgers components (logistic onset, reversible pulse).
The noise model is 0.5 mm Gaussian random error per reading plus a day-specific Gaussian bias gradient (SD 0.02 mm/m) that accumulates from the borehole bottom.

## Field data

The inclinometer readings from the Ningming landslide are not distributed. They are available from the corresponding author on reasonable request.
With the files placed in `data/field/` (format in `data/field/README.md`), run

```bash
cd src
python revision/run_experiments.py 4          # all groups; or e.g. `4 main,dataonly`
python revision/analyze_runs.py
python revision/field_denoise.py
python revision/run_ceemdan.py 4 field
```

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the archived release:

Zhao Y, Li Y, Zhang H, Xu Y, Peng Z, Huang J (2026) CreepPINN: code and synthetic-field generator for creep-constrained reconstruction of borehole inclinometer displacement fields (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25379377

The concept DOI https://doi.org/10.5281/zenodo.25379376 always resolves to the latest version.

## License

MIT, see `LICENSE`.
