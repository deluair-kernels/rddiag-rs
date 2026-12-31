import sys
import time

import numpy as np

x, y = np.loadtxt(sys.argv[1], skiprows=1, delimiter=",", unpack=True)
h = float(sys.argv[2])
start = time.perf_counter_ns()
u = x / h
active = np.abs(u) < 1
y, u = y[active], u[active]
w = 1 - np.abs(u)
d = u >= 0
design = np.column_stack((np.ones(len(u)), d, u, d * u))
weighted = design.T * w
bread = np.linalg.inv(weighted @ design)
coef = bread @ (weighted @ y)
psi = (bread[1] @ weighted) * (y - design @ coef)
se = np.sqrt(psi @ psi)
print((time.perf_counter_ns() - start) / 1e6, coef[1], se, len(y))
