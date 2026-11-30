"""Copy n evenly spaced Arrow files of a load_from_disk dataset to a local dir, with a trimmed state.json.

For speed runs on lem while Lustre is slow (plan/lines/line6_fp8.md): a job reads the copy from
node-local NVMe instead of mapping all 12,990 FineWeb files.

    python scripts/fineweb_local_subset.py <dataset dir> <local dir> <n files>
"""

import json
import os
import shutil
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
with open(os.path.join(src, "state.json")) as f:
    state = json.load(f)
files = state["_data_files"]
state["_data_files"] = files[:: len(files) // n][:n]
for name in [f["filename"] for f in state["_data_files"]] + ["dataset_info.json"]:
    shutil.copy(os.path.join(src, name), os.path.join(dst, name))
with open(os.path.join(dst, "state.json"), "w") as f:
    json.dump(state, f, indent=2)
print(f"fineweb_local_subset: {n} of {len(files)} files copied to {dst}")
