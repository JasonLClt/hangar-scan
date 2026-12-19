"""Fetch the STL attached to a scan-request issue.

usage: issue_scan.py <issue body file> <dest dir>
Prints the path of the STL. Exits 2 with a message if none is found.
"""
import io, os, re, sys, urllib.request, zipfile

body = open(sys.argv[1], encoding="utf-8").read()
dest = sys.argv[2]
os.makedirs(dest, exist_ok=True)
urls = re.findall(r"https://github\.com/(?:user-attachments/files|[^/\s]+/[^/\s]+/files)/[^\s)\]\"']+", body)
urls += re.findall(r"https://[^\s)\]\"']+\.(?:stl|STL|zip|ZIP)\b", body)
seen = []
for u in urls:
    if u not in seen:
        seen.append(u)
if not seen:
    print("No attachment link found in the issue. Drag the .stl (or a .zip of it) into the Object STL box.")
    sys.exit(2)
for u in seen:
    req = urllib.request.Request(u, headers={"User-Agent": "hangar-scan"})
    data = urllib.request.urlopen(req, timeout=300).read()
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".stl") and not n.startswith("__MACOSX")]
            if not names:
                continue
            out = os.path.join(dest, "object.stl")
            open(out, "wb").write(z.read(names[0]))
    else:
        out = os.path.join(dest, "object.stl")
        open(out, "wb").write(data)
    import trimesh
    m = trimesh.load(out, force="mesh")
    if len(m.faces) == 0:
        continue
    print(out)
    sys.exit(0)
print("The attachment could not be read as an STL (or a zip containing one).")
sys.exit(2)
