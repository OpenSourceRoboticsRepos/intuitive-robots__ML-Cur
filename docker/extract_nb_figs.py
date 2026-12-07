"""Save the PNG outputs of an executed notebook as files."""
import base64, os, sys
import nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
n = 0
for ci, c in enumerate(nb.cells):
    for o in c.get("outputs", []):
        png = o.get("data", {}).get("image/png")
        if png:
            n += 1
            p = os.path.join(out, f"{stem}_cell{ci}_{n}.png")
            open(p, "wb").write(base64.b64decode(png))
print(f"[demo]   {n} figures saved from {stem}")
