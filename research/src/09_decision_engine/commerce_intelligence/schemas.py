import csv
from pathlib import Path
import numpy as np
import pandas as pd

COUNTS = ['Administrative', 'Informational', 'ProductRelated']
DURATIONS = [k + '_Duration' for k in COUNTS]
EXTRA = ['ProductRelatedPageShare', 'ProductRelatedDurationShare', 'AverageProductPageDuration']
RATES = ['BounceRates', 'ExitRates', 'SpecialDay']
CODES = ['OperatingSystems', 'Browser', 'Region', 'TrafficType']
TEXT = ['Month', 'VisitorType']
BOOL = {True: True, False: False, 'true': True, 'false': False, '1': True, '0': False}


def frame(data):
    if isinstance(data, (str, Path)):
        with open(data, encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f), [])
        if not header or len(set(header)) != len(header):
            raise ValueError('Empty or duplicate CSV header')
        data = pd.read_csv(data, dtype={'session_id': str}, float_precision='round_trip')
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError('Expected nonempty records with unique fields')
    return data.reset_index(drop=True).copy()


def validate(data, info):
    d = frame(data)
    fields = [c for c in info['feature_schema'] if c not in EXTRA]
    missing = set(fields) - set(d)
    if missing:
        raise ValueError('Missing fields: ' + ', '.join(sorted(missing)))
    ids = d.get('session_id', pd.Series(range(len(d))))
    if ids.isna().any() or ids.astype(str).str.strip().eq('').any() or ids.astype(str).duplicated().any():
        raise ValueError('session_id must be nonempty and unique')
    warnings = [[info['known_limitations']] for _ in range(len(d))]
    for c in fields:
        s = d[c]
        if s.isna().any():
            raise ValueError(f'{c}: missing value')
        if c in TEXT:
            if not s.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
                raise ValueError(f'{c}: expected text')
            d[c] = s.str.strip()
        elif c == 'Weekend':
            d[c] = s.map(lambda x: BOOL.get(str(x).lower().strip()))
            if d[c].isna().any():
                raise ValueError('Weekend: expected true/false or 0/1')
        else:
            if s.map(lambda x: isinstance(x, (bool, np.bool_))).any():
                raise ValueError(f'{c}: boolean not numeric')
            val = pd.to_numeric(s, errors='coerce')
            if np.iscomplexobj(val) or not np.isfinite(val).all() or (val < 0).any():
                raise ValueError(f'{c}: expected finite nonnegative values')
            if c in RATES and (val > 1).any():
                raise ValueError(f'{c}: expected [0,1]')
            if c in COUNTS + CODES:
                if (val % 1 != 0).any() or (val > 2**53-1).any() or (c in CODES and (val < 1).any()):
                    raise ValueError(f'{c}: invalid count or category code')
                val = val.astype('int64')
            d[c] = val
        levels = info['categories'].get(c)
        if levels is not None:
            for j in d.index[~d[c].isin(levels)]:
                warnings[j].append(f'{c}: unknown category {d.at[j,c]}, encoded as all zeros')
        elif c in info['ranges']:
            low, high = info['ranges'][c]
            for j in d.index[~d[c].between(low,high)]:
                warnings[j].append(c + ': outside training range')
    return d[fields].copy(), ids.tolist(), warnings
