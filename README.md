## pyofn
Python package for ordered fuzzy numbers

## Installation
The package can be download and install form github usig `pip`:

```bash
pip install "pyofn @ git+https://github.com/amarszalek/pyofn.git"
```

Optional extras (same command with the extra name in brackets):

```bash
pip install "pyofn[garch] @ git+https://github.com/amarszalek/pyofn.git"   # joblib: parallel empirical_batch
pip install "pyofn[vae] @ git+https://github.com/amarszalek/pyofn.git"     # TensorFlow: pyofn.ofc_vae
```

## Batch construction of Empirical OFC
```python
from pyofn.ofcandle import empirical_batch
res = empirical_batch(days, {'wtype': 'volume', 'param_c': 'std', 'dim': 11})
res.ofc   # (N, 2, dim) branches [f, g]; res.s, res.c, res.ab, res.long
```

## Ordered Fuzzy GARCH: node (marginal) layer
```python
from pyofn.ofgarch import OFCLayout, NodeGARCH
layout = OFCLayout(11, coords='oriented')
Y, long = layout.to_matrix(res.ofc, res.long)          # (T, 22) + orientation bit
fit = NodeGARCH(layout, param='functional', deg=2).fit(Y)
print(fit.summary())                                   # sandwich standard errors
fit.interval(('rho', 0), method='profile')             # persistence at node 0
layout.defuzzify(fit.forecast(5))                      # crisp (CoG) forecasts, h = 1..5
```

## Full model: correlations, forecasts, simulation
`OFGARCH` adds a correlation layer (CCC or DCC) to the node layer, so whole candles can be
sampled and prediction intervals read off the simulated paths.

```python
import numpy as np
from pyofn.ofcandle import empirical_batch
from pyofn.ofgarch import OFGARCH, CCC, DCC

# 1000 days of 390 ticks: log-prices in % relative to the open, GARCH-type daily scale
rng = np.random.default_rng(0)
days, h, r = [], 1.0, 0.0
for _ in range(1000):
    h = 0.05 + 0.10 * r ** 2 + 0.85 * h
    path = np.sqrt(h / 390) * np.r_[0, np.cumsum(rng.standard_normal(390))]
    r = path[-1]
    days.append(path)
res = empirical_batch(days, {'wtype': 'clear', 'param_c': 'std', 'dim': 11})

train = slice(0, 800)
fit = OFGARCH(corr=CCC()).fit(res.ofc[train], res.long[train])   # or corr=DCC()

fc = fit.forecast(5)                  # 1..5 days after the training sample
fc.H                                  # (5, 22) second moments of the nodes
fc.defuzzify('scog', alpha=0.5)       # (5,) crisp volatility forecasts
fc.interval('range', level=0.9)       # (5, 2) prediction intervals for the support width
S = fc.sample(1000, seed=1)           # (1000, 5, 2, 11) joint paths of monotone candles

# one-step forecasts for every test day, parameters fixed
fcs = list(fit.rolling(1, res.ofc, res.long, start=800))[:-1]
lo, hi = np.array([f.interval('range', 0.9, n=2000)[0] for f in fcs]).T
```

- With correlations the model works in canonical coordinates (f = lower branch, g = upper branch).
  `OFGARCH(corr=None)` keeps the oriented coordinates and gives `H` and `defuzzify` only.
- `sample` and `interval` resample whole days of training residuals (`innov='bootstrap'`) by default.
  Gaussian innovations (`innov='gauss'`) miss the skewness of the outer nodes.
- Intervals do not account for parameter uncertainty.
- A positive DCC `a` alone is not evidence of time-varying correlations: it is positive on permuted
  days as well.

## Development and tests
```bash
git clone https://github.com/amarszalek/pyofn.git
cd pyofn
pip install -e ".[test,garch]"
pytest tests
```