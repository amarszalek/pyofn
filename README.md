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

## Development and tests
```bash
git clone https://github.com/amarszalek/pyofn.git
cd pyofn
pip install -e ".[test,garch]"
pytest tests
```