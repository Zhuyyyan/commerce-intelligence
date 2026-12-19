from pathlib import Path
import hashlib
import json
import pandas as pd

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parent
ART = HOME / 'artifacts'
OUT = HOME / 'results'
DESIGN = HOME / 'configs/design.json'
CFG = json.loads(DESIGN.read_text(encoding='utf8'))
MODELS = CFG['models']
DEFAULT = CFG['default']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and HOME not in p.parents}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f'File integrity error: {path.name}')
    return path
