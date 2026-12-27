# -*- coding: utf-8 -*-
"""Przykład pełnego modelu z README musi się uruchamiać i dawać opisane kształty."""
import re
from pathlib import Path

import numpy as np


def test_przyklad_ofgarch():
    text = (Path(__file__).parents[1] / 'README.md').read_text(encoding='utf-8')
    blocks = [b for b in re.findall(r'```python\n(.*?)```', text, re.S) if 'OFGARCH(' in b]
    assert len(blocks) == 1
    ns = {}
    exec(blocks[0], ns)
    fc = ns['fc']
    assert fc.H.shape == (5, 22) and fc.defuzzify().shape == (5,)
    assert fc.interval('range', level=0.9).shape == (5, 2)
    assert ns['S'].shape == (1000, 5, 2, 11)
    # przedziały jednokrokowe: jeden na dzień testowy, pokrycie w okolicy 90%
    ofc = ns['res'].ofc[800:]
    width = np.abs(ofc[:, 1, 0] - ofc[:, 0, 0])
    assert len(ns['lo']) == len(width) == 200
    assert 0.84 <= np.mean((width >= ns['lo']) & (width <= ns['hi'])) <= 0.96