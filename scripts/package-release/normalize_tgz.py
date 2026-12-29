"""Rewrites a .tgz byte-for-byte reproducibly, keeping file modes. Arguments: <source tgz> <output tgz> <epoch>."""

import gzip
import io
import sys
import tarfile

src_tgz, dst_tgz, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])

with tarfile.open(src_tgz, "r:gz") as tin:
    members = sorted(tin.getmembers(), key=lambda m: m.name)
    entries = []
    for m in members:
        data = None
        if m.isfile():
            fobj = tin.extractfile(m)
            data = fobj.read() if fobj is not None else b""
        entries.append((m, data))

with open(dst_tgz, "wb") as raw_out:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tout:
            for m, data in entries:
                info = tarfile.TarInfo(name=m.name)
                info.type = m.type
                info.mode = m.mode
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = epoch
                info.pax_headers = {}
                if m.isfile():
                    info.size = len(data)
                    tout.addfile(info, io.BytesIO(data))
                elif m.isdir():
                    tout.addfile(info)
                else:
                    print(f"ERROR: Unexpected non-file/non-dir entry in npm tarball: {m.name}", file=sys.stderr)
                    sys.exit(1)
