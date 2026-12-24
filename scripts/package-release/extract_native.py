"""Extracts the native libraries and the DSP library from the AAR. Arguments: <aar> <output dir>."""

import os
import sys
import zipfile

aar_path, out_root = sys.argv[1], sys.argv[2]
mapping = [
    ("jni/arm64-v8a/libroar.so", "lib/arm64-v8a/libroar.so", 0o755),
    ("jni/arm64-v8a/libroar_vulkan.so", "lib/arm64-v8a/libroar_vulkan.so", 0o755),
    ("jni/arm64-v8a/libroar_hexagon.so", "lib/arm64-v8a/libroar_hexagon.so", 0o755),
    ("jni/x86_64/libroar.so", "lib/x86_64/libroar.so", 0o755),
    ("assets/dsp/libggml-htp-v75.so", "dsp/libggml-htp-v75.so", 0o755),
    ("assets/dsp/libggml-htp-v75.so.sha256", "dsp/libggml-htp-v75.so.sha256", 0o644),
]

with zipfile.ZipFile(aar_path, "r") as zf:
    names = set(zf.namelist())
    missing = [src for src, _, _ in mapping if src not in names]
    if missing:
        print(f"ERROR: AAR is missing required native files for packaging: {missing}", file=sys.stderr)
        sys.exit(1)
    for src, dst_rel, mode in mapping:
        dst = os.path.join(out_root, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(zf.read(src))
        os.chmod(dst, mode)
