"""Portable Push-T targets and a simulation-only Windows import path."""

import sys

import numpy as np

from screen_pusht_hard import ROOT

MEAN = np.array([-0.0087, 0.0068], dtype=np.float32)
STD = np.array([0.2019, 0.2002], dtype=np.float32)


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        def obs(i):
            return {key: data[key][None, i:i+1] for key in ("visual", "proprio")}

        return dict(hard_v3={"seed": int(data["seed"])}, goal_H=5,
                    state_0=data["state_0"], state_g=data["state_g"],
                    gt_actions=data["gt_actions"], obs_0=obs(0), obs_g=obs(1))


def setup_simulator():
    upstream = ROOT / "02_external/dino_wm"
    if sys.platform != "win32":
        sys.path.insert(0, str(upstream))
        return False

    # Isolate Push-T from the unrelated PointMaze/MuJoCo registration and
    # unused torch import. Physics, rendering, wrapper and vector API are upstream.
    local = ROOT / ".venv/pusht_sim_src"
    (local / "env/pusht").mkdir(parents=True, exist_ok=True)
    for name in ("env/venv.py", "env/pusht/__init__.py", "env/pusht/pusht_wrapper.py",
                 "env/pusht/pusht_env.py"):
        src = (upstream / name).read_text(encoding="utf-8")
        if name.endswith("/pusht_env.py"):
            src = src.replace("import torch\n", "")
        (local / name).write_text(src, encoding="utf-8")
    registration = (upstream / "env/__init__.py").read_text(encoding="utf-8")
    pusht = registration.split("register(")[1]
    (local / "env/__init__.py").write_text(
        "from gym.envs.registration import register\nregister(" + pusht,
        encoding="utf-8")
    # All Push-T observations and info fields are NumPy values.
    (local / "utils.py").write_text(
        "import numpy as np\ndef aggregate_dct(rows):\n"
        "    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}\n",
        encoding="utf-8")
    sys.path.insert(0, str(local))
    return True
