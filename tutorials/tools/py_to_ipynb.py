"""Generate the executed Jupyter notebook (.ipynb) of a tutorial from its Jupytext-percent source (.py).

The .py file is the source: edit it, then regenerate the notebook with

    python tutorials/tools/py_to_ipynb.py packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py

(from the repository root, in a Python environment that can import GeoHawk and has nbformat, nbclient
and ipykernel). What it does, mechanically:

1. split the .py at its `# %%` cell markers, one notebook cell per .py cell: `# %% [markdown]` cells
   become markdown cells (the leading "# " of each line removed), `# %%` cells become code cells,
   their text unchanged;
2. put one short markdown note on top saying that the notebook is generated;
3. run every cell from the top, in the folder of the .py file, with the chosen Jupyter kernel
   (`--kernel`, default `python3`);
4. attach every PNG figure a cell saved with `savefig(OUT / "<name>.png")` during this run to that
   cell's outputs, so the figures can be seen in the notebook (the tutorials save their figures
   to files and close them instead of showing them, so that they also run as plain scripts);
5. remove volatile metadata (timings, kernel paths) but keep the outputs.

`--verify` only checks that the cells of an existing notebook equal the cells of the .py file.
Set GEOHAWK_TUTORIAL_DEVICE=cpu (or gpu) in the environment to choose the device of the run.
"""
import argparse
import base64
import os
import re
import sys
import time
from pathlib import Path

import nbformat

NOTE = ("*Generated from `{py}`, executed, with its figures attached. Do not edit this notebook: "
        "edit `{py}`, then regenerate it from the repository root with*\n\n"
        "    python tutorials/tools/py_to_ipynb.py {rel}")


def split_cells(text):
    """List of (kind, source) from a Jupytext-percent text; kind is 'markdown' or 'code'."""
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    if parts[0].strip():
        raise ValueError("text before the first '# %%' cell marker")
    cells = []
    for i in range(1, len(parts), 2):
        tag, body = parts[i].strip(), parts[i + 1].strip("\n")
        if tag == "[markdown]":
            lines = []
            for ln in body.split("\n"):
                if not (ln.startswith("#") or ln.strip() == ""):
                    raise ValueError(f"non-comment line in a markdown cell: {ln!r}")
                lines.append(ln[2:] if ln.startswith("# ") else ln[1:] if ln.startswith("#") else ln)
            cells.append(("markdown", "\n".join(lines)))
        elif tag == "":
            cells.append(("code", body))
        else:
            raise ValueError(f"unknown cell marker '# %%{parts[i]}'")
    return cells


def verify(py, ipynb):
    """True if the notebook's cells (after the generated note) equal the cells of the .py file."""
    want = split_cells(Path(py).read_text())
    nb = nbformat.read(ipynb, as_version=4)
    got = [(c.cell_type, c.source) for c in nb.cells[1:]]
    ok = got == want
    print(f"verify {ipynb}: {len(want)} cells in .py, {len(got)} after the note; identical = {ok}")
    if not ok:
        for n, (a, b) in enumerate(zip(want, got)):
            if a != b:
                print(f"  first difference at cell {n + 1}: {a[0]} vs {b[0]}")
                break
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("py", help="the tutorial source, e.g. packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py")
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel name used for the run")
    ap.add_argument("--verify", action="store_true", help="only compare an existing .ipynb with the .py")
    args = ap.parse_args()
    py = Path(args.py).resolve()
    ipynb = py.with_suffix(".ipynb")
    if args.verify:
        sys.exit(0 if verify(py, ipynb) else 1)

    # The repository's top folder, found the same way the tutorials find it: the nearest folder holding
    # CITATION.cff that is not one part's folder packages/<part>/ (GeoHawk split into several parts).
    repo = next(p for p in py.parents if (p / "CITATION.cff").is_file() and p.parent.name != "packages")
    rel = py.relative_to(repo)
    cells = [nbformat.v4.new_markdown_cell(NOTE.format(py=py.name, rel=rel))]
    for kind, src in split_cells(py.read_text()):
        cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown"
                     else nbformat.v4.new_code_cell(src))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)",
                                  "language": "python"}}

    from nbclient import NotebookClient
    t0 = time.time()
    NotebookClient(nb, kernel_name=args.kernel, timeout=None,
                   resources={"metadata": {"path": str(py.parent)}}).execute()
    print(f"executed {rel} with kernel {args.kernel!r} in {time.time() - t0:.0f} s")

    out_dir = repo / "tutorials" / "_out" / py.parent.name
    n_fig = 0
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        for name in re.findall(r'savefig\(\s*OUT\s*/\s*"([^"]+\.png)"', c.source):
            f = out_dir / name
            if not f.exists() or f.stat().st_mtime < t0:
                raise RuntimeError(f"{f} was not written by this run")
            c.outputs.append(nbformat.v4.new_output(
                "display_data", data={"image/png": base64.b64encode(f.read_bytes()).decode(),
                                      "text/plain": f"<figure {name}>"}))
            n_fig += 1
        c.metadata.pop("execution", None)
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)",
                                  "language": "python"},
                   "language_info": {"name": "python"}}
    nbformat.validate(nb)
    nbformat.write(nb, ipynb)
    print(f"wrote {ipynb.relative_to(repo)}: {len(nb.cells)} cells, {n_fig} figures attached, "
          f"{ipynb.stat().st_size / 1e6:.2f} MB")
    if not verify(py, ipynb):
        sys.exit(1)


if __name__ == "__main__":
    main()
