from numbers import Integral, Real
from fractions import Fraction
import math
import numpy as np


def allocate(results,k=None,fraction=None):
    if (k is None)==(fraction is None):
        raise ValueError('Supply exactly one capacity')
    if fraction is not None:
        if isinstance(fraction,bool) or not isinstance(fraction,Real) or not math.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError('fraction must be in [0,1]')
        k=math.floor(Fraction(str(fraction))*len(results))
    if isinstance(k,bool) or not isinstance(k,Integral) or k<0:
        raise ValueError('k must be a nonnegative integer')
    out=results.sort_values(['probability','source_row'],ascending=[False,True]).head(int(k)).copy()
    out.insert(0,'rank',np.arange(1,len(out)+1))
    return out.reset_index(drop=True)
