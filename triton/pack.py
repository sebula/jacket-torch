"""pack.py WHEEL HELPER OUT: puts the built driver helper into the wheel; stops if a file of NVIDIA's is in it"""
import base64, hashlib, os, re, sys, zipfile
w, h, out = sys.argv[1:]; os.makedirs(out, exist_ok=True); o = f"{out}/{os.path.basename(w)}"
z = zipfile.ZipFile(w); names = z.namelist(); bad = [n for n in names if re.search(r"libdevice[^/]*\.bc|ptxas|nvdisasm|cuobjdump|cupti|/cuda[^/]*\.h$|backends/nvidia/(bin|include)/", n)]
if bad: sys.exit(f"NVIDIA's files in the wheel: {bad[:5]}")
rec = [n for n in names if n.endswith(".dist-info/RECORD")][0]; add = "triton/backends/nvidia/" + os.path.basename(h); d = open(h, "rb").read()
with zipfile.ZipFile(o, "w", zipfile.ZIP_DEFLATED) as y:
    for i in z.infolist():
        if i.filename not in (rec, add): y.writestr(i, z.read(i))
    y.writestr(add, d)
    sha = base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b"=").decode()
    y.writestr(rec, "".join(l + "\n" for l in z.read(rec).decode().splitlines() if not l.startswith(add + ",")) + f"{add},sha256={sha},{len(d)}\n")
print(o, os.path.getsize(o) >> 20, "MiB", len(names) + 1, "files")
