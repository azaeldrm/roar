"""Checks that the Maven zip holds the exact --aar bytes under the released version. Arguments: <aar> <maven zip> <version>."""

import sys
import zipfile

aar_path, maven_zip_path, ver = sys.argv[1], sys.argv[2], sys.argv[3]
prefix = "dev/azaeldrm/roar/roar-android/"
expected_aar = f"{prefix}{ver}/roar-android-{ver}.aar"
expected_pom = f"{prefix}{ver}/roar-android-{ver}.pom"

try:
    with zipfile.ZipFile(maven_zip_path, "r") as zf:
        names = zf.namelist()
        name_set = set(names)
        if expected_aar not in name_set:
            print(f"ERROR: Maven zip missing expected AAR entry: {expected_aar}", file=sys.stderr)
            sys.exit(1)
        if expected_pom not in name_set:
            print(f"ERROR: Maven zip missing expected POM entry: {expected_pom}", file=sys.stderr)
            sys.exit(1)

        # Ensure no mismatched version directory exists under dev/azaeldrm/roar/roar-android/.
        version_dirs = set()
        for n in names:
            if n.startswith(prefix):
                rest = n[len(prefix):]
                if "/" in rest:
                    version_dirs.add(rest.split("/", 1)[0])
        if version_dirs != {ver}:
            print(
                f"ERROR: Maven zip version directories {sorted(version_dirs)} do not match expected ['{ver}']",
                file=sys.stderr,
            )
            sys.exit(1)

        with open(aar_path, "rb") as f:
            aar_bytes = f.read()
        zip_aar_bytes = zf.read(expected_aar)
        if zip_aar_bytes != aar_bytes:
            print(
                f"ERROR: {expected_aar} inside Maven zip ({len(zip_aar_bytes)} bytes) is not byte-identical to --aar ({len(aar_bytes)} bytes)",
                file=sys.stderr,
            )
            sys.exit(1)
except (zipfile.BadZipFile, OSError) as exc:
    print(f"ERROR: Failed to read Maven zip {maven_zip_path}: {exc}", file=sys.stderr)
    sys.exit(1)

print(f"  OK: {expected_aar} is byte-identical to --aar")
