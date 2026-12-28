"""run.py with the exploratory pretrained-GIN presets (see v2p.py). Same CLI as run.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v2lib as L, v2p
v2p.install()
from v2lib import Cfg
EXTRA = [Cfg("p", views="p"), Cfg("pe", views="pe"), Cfg("spe", views="spe"), Cfg("pe_rand", views="re")]
src = open(f"{HERE}/run.py").read().replace("PRESETS = {c.name: c for c in [", "PRESETS = {c.name: c for c in EXTRA + [")
exec(compile(src, f"{HERE}/run.py", "exec"), {"__name__": "__main__", "EXTRA": EXTRA, "__file__": f"{HERE}/run.py"})
