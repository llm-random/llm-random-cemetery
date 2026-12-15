#!/usr/bin/env bash
# Put the GDN-2 kernel's packages in a folder, for PYTHONPATH.
#
#   scripts/gdn2_pylib.sh ~/gdn2_tools/pylib
#   PYTHONPATH=~/gdn2_tools/pylib python main.py ...
#
# src/core/gdn2.py runs fla-core's chunked Triton kernel (fla.ops.gdn2, MIT) on a GPU. The
# package is not in pixi.toml: pixi.lock is pinned at format v6, and every current pixi
# rewrites it to v7 and re-solves the environment (tests/test_repo_hygiene.py). So the two
# wheels below live in a folder of their own until they are declared. fla-core needs einops
# and packaging, and the environment already has packaging; it does not need transformers.
# See documents/notes/gdn2_baseline_plan.md, "The kernel".
#
# A wheel is unpacked only if its sha256 is the one written here. Both are pure Python, so
# one folder serves x86-64 and aarch64, and the folder can be copied to a cluster as it is:
#
#   tar -C ~/gdn2_tools -cf - pylib | ssh <cluster> 'mkdir -p gdn2_tools && tar -C gdn2_tools -xf -'
#
# The folder must not exist yet. It appears whole or not at all.
set -euo pipefail

WHEELS=(
    "https://files.pythonhosted.org/packages/fb/7a/895d31c3ae543ddd517ec44c09c15740ada20e589156778096a8650214a0/fla_core-0.6.1-py3-none-any.whl e8834fdee5f7886e9bc71923916d0e6c3bb2a3ff8ce4538dcc16d1f4190f2dd7"
    "https://files.pythonhosted.org/packages/2a/09/f8d8f8f31e4483c10a906437b4ce31bdf3d6d417b73fe33f1a8b59e34228/einops-0.8.2-py3-none-any.whl 54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193"
)

TARGET="${1:-}"
if [[ -z "$TARGET" ]]; then
    echo "usage: $0 <folder>" >&2
    exit 2
fi
if [[ -e "$TARGET" ]]; then
    echo "error: '$TARGET' exists; remove it first to rebuild it" >&2
    exit 2
fi
mkdir -p "$(dirname "$TARGET")"
BUILD="$(mktemp -d "$(dirname "$TARGET")/.gdn2_pylib.XXXXXX")"
trap 'rm -rf "$BUILD"' EXIT
mkdir "$BUILD/wheels" "$BUILD/pylib"

for entry in "${WHEELS[@]}"; do
    read -r url sha256 <<<"$entry"
    wheel="$BUILD/wheels/$(basename "$url")"
    curl -fsSL --retry 3 -o "$wheel" "$url"
    # -I: python reads the wheel as data and imports nothing from around it.
    python3 -I - "$wheel" "$sha256" "$BUILD/pylib" <<'EOF'
import hashlib, os, sys, zipfile

wheel, expected, target = sys.argv[1:]
with open(wheel, "rb") as f:
    actual = hashlib.sha256(f.read()).hexdigest()
name = os.path.basename(wheel)
if actual != expected:
    sys.exit(f"error: {name} has sha256 {actual}, expected {expected}; nothing unpacked")
with zipfile.ZipFile(wheel) as archive:
    archive.extractall(target)
with open(os.path.join(target, "GDN2_PYLIB.txt"), "a") as f:
    f.write(f"{name} sha256 {actual}\n")
print(f"{name}: sha256 matches, unpacked")
EOF
done

mv "$BUILD/pylib" "$TARGET"
echo "done: PYTHONPATH=$TARGET"
