"""Compile every code cell of every notebook (skipping !shell and %magic lines).
Run before uploading a notebook to Kaggle:  python scripts/check_notebooks.py"""
import json, sys, glob, ast
bad = 0
for p in sorted(glob.glob("notebooks/*.ipynb")):
    nb = json.load(open(p, encoding="utf-8"))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        code = "\n".join("pass" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
        try:
            ast.parse(code)
        except SyntaxError as e:
            bad += 1
            print(f"FAIL {p} cell {i} line {e.lineno}: {e.msg}\n   {(e.text or '').strip()}")
print(f"{'OK' if not bad else str(bad) + ' error(s)'}: {len(glob.glob('notebooks/*.ipynb'))} notebooks checked")
sys.exit(1 if bad else 0)
