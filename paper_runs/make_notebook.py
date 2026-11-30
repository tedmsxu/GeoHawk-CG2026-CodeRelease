# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Affero General Public License for
# more details.  You should have received a copy of the GNU Affero General
# Public License along with GeoHawk.  If not, see
# <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

"""Run one CG2026 reproduction notebook and write it, executed, with its figures attached.

The source of every notebook is paper_runs/<name>.py in Jupytext-percent form (`# %%` cell markers,
`# %% [markdown]` for text cells). This script, run from anywhere,

1. splits the .py into notebook cells (the leading "# " of markdown lines removed);
2. runs every cell from the top in a Jupyter kernel, in the folder of the .py file;
3. attaches every PNG that a cell saved with `savefig(OUT / "<file>.png")` during this run (OUT is
   out/<name>/ next to the notebook) to that cell's outputs;
4. writes paper_runs/<name>.ipynb.

A cell that raises (for example the hardware check, or a failed CHECK) stops the run; the notebook is
then written with the cells executed so far and the error, and the exit code is 1.

    python paper_runs/make_notebook.py paper_runs/4_5_flat_reflector_rtm.py

Needs nbformat, nbclient and ipykernel. Adapted from tutorials/tools/py_to_ipynb.py of the GeoHawk
repository (same cell rules).
"""
import argparse
import base64
import re
import sys
import time
from pathlib import Path

import nbformat

NOTE = ("*Generated from `{py}` and executed. Do not edit this notebook: edit `{py}`, then run "
        "`python make_notebook.py {py}` in this folder.*")


def split_cells(text):
    """List of (kind, source) from a Jupytext-percent text; kind is 'markdown' or 'code'."""
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind is not None:
                cells.append((kind, buf))
            kind, buf = ("markdown" if m.group(1) else "code"), []
            continue
        if kind is None:
            if line.strip():
                raise ValueError("text before the first '# %%' cell marker")
            continue
        buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        out.append((kind, "\n".join(lines)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("py", help="the notebook source, e.g. paper_runs/4_5_flat_reflector_rtm.py")
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel name used for the run")
    args = ap.parse_args()
    py = Path(args.py).resolve()
    cells = [nbformat.v4.new_markdown_cell(NOTE.format(py=py.name))]
    for kind, src in split_cells(py.read_text()):
        cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
                   "language_info": {"name": "python"}}

    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    t0 = time.time()
    failed = None
    try:
        NotebookClient(nb, kernel_name=args.kernel, timeout=None,
                       resources={"metadata": {"path": str(py.parent)}}).execute()
    except CellExecutionError as e:
        failed = e
    print(f"executed {py.name} with kernel {args.kernel!r} in {time.time() - t0:.0f} s"
          + (" -- STOPPED BY AN ERROR" if failed else ""))

    out_dir = py.parent / "out" / py.stem
    n_fig = 0
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        for name in re.findall(r'savefig\(\s*OUT\s*/\s*"([^"]+\.png)"', c.source):
            f = out_dir / name
            if f.exists() and f.stat().st_mtime >= t0:
                c.outputs.append(nbformat.v4.new_output(
                    "display_data", data={"image/png": base64.b64encode(f.read_bytes()).decode(),
                                          "text/plain": f"<figure {name}>"}))
                n_fig += 1
            elif not failed:
                raise RuntimeError(f"{f} was not written by this run")
        c.metadata.pop("execution", None)
    nbformat.validate(nb)
    ipynb = py.with_suffix(".ipynb")
    nbformat.write(nb, ipynb)
    print(f"wrote {ipynb.name}: {len(nb.cells)} cells, {n_fig} figures attached, {ipynb.stat().st_size / 1e6:.2f} MB")
    if failed:
        print(str(failed).splitlines()[-1] if str(failed).strip() else "cell error", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
