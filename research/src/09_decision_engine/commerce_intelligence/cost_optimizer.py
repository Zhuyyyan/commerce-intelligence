from fractions import Fraction
from numbers import Real
import math
import numpy as np

GRID = np.arange(1,100)/100


def costs(fp, fn):
    for v in [fp,fn]:
        if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<=0:
            raise ValueError('Both costs must be finite positive numbers')
    return Fraction(str(fp)), Fraction(str(fn))


def grid_counts(y,p):
    y,p = np.asarray(y), np.asarray(p)
    return [[int(((p>t)&(y==0)).sum()), int(((p<=t)&(y==1)).sum())] for t in GRID]


def empirical(grid, fp, fn):
    a,b = costs(fp,fn)
    # Exact decimal comparisons keep ties stable for fractional costs.
    j = min(range(99),key=lambda i:(grid[i][0]*a+grid[i][1]*b, abs(i-49),i))
    return float(GRID[j])


def bayesian(fp,fn):
    a,b = costs(fp,fn)
    return float(a/(a+b))
