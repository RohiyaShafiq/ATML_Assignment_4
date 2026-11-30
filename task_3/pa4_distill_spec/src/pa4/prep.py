"""Dataset preparation wrappers around the course repository's own scripts (scripts/setup_data.py)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

from .config import DATA_REPO


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("setup_data", DATA_REPO / "scripts" / "setup_data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["setup_data"] = mod
    spec.loader.exec_module(mod)
    return mod


def prepare_public(full: bool = False) -> None:
    """full=True runs the official `setup_data.py --public` (also downloads C4/WikiText/HellaSwag windows used
    by other tasks; slow because C4 is streamed).  full=False materialises only the two GSM8K files Task 3 needs,
    with *exactly the code and revision lock of the official script*."""
    if full:
        subprocess.run([sys.executable, "scripts/setup_data.py", "--public"], cwd=DATA_REPO, check=True)
        return
    sd = _load_setup_module()
    rev = sd.revisions()                                   # writes data/local_source_revisions.json on first run
    from datasets import load_dataset
    sd.PUBLIC.mkdir(exist_ok=True, parents=True)
    for tag, spec, split, name in [("gsm8k", "main", "train", "gsm8k_train"), ("gsm8k", "main", "test", "gsm8k_test")]:
        fn = f"{name}_locked.jsonl.gz"
        if (sd.PUBLIC / fn).exists():
            print("exists:", fn); continue
        selected = sd.read(sd.MAN / f"{name}_ids.jsonl")
        ds = load_dataset(sd.REPOS[tag][1], spec, split=split, revision=rev[tag])
        if max(x["row_index"] for x in selected) >= len(ds):
            raise RuntimeError(f"Invalid {name} indices")
        sd.save_lines(sd.PUBLIC / fn, (dict(order=x["order"], source_row_index=x["row_index"],
                                            example=dict(ds[x["row_index"]]),
                                            source_sha256=sd.hash_text(json_dumps(dict(ds[x["row_index"]]))))
                                       for x in selected))


def json_dumps(o):
    import json
    return json.dumps(o, sort_keys=True, default=str)


def prepare_prefix_banks(limit: int | None = None, force: bool = False) -> None:
    """Official teacher + original-draft prefix banks (needs a CUDA GPU; ~20-40 min on a T4).

    The course script passes `generator=` to `model.generate`, which transformers==4.57.1 rejects
    ("model_kwargs not used by the model: ['generator']").  We therefore run a *patched copy* that seeds
    the global torch RNG with the same per-prompt seed instead.  Everything else (prompts, caps,
    positions, record format, repetition_penalty behaviour) is unchanged; the original file is not modified."""
    import re
    src = (DATA_REPO / "scripts" / "setup_data.py").read_text()
    n1 = len(re.findall(r"gen=torch\.Generator\(device='cuda'\)\.manual_seed\(", src))
    src = re.sub(r"gen=torch\.Generator\(device='cuda'\)\.manual_seed\(", "gen=torch.manual_seed(", src)
    n2 = src.count("generator=gen,")
    src = src.replace("generator=gen,", "")
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"unexpected setup_data.py layout (patch hits: {n1}, {n2}); not patching")
    patched = DATA_REPO / "scripts" / "setup_data_patched.py"
    patched.write_text(src)
    cmd = [sys.executable, "scripts/setup_data_patched.py", "--prefix-banks"]
    if limit:
        cmd += ["--limit-prefix-prompts", str(limit)]
    if force:
        cmd += ["--force"]
    subprocess.run(cmd, cwd=DATA_REPO, check=True)
