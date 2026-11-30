# Contributing to GeoHawk

Thank you for helping. This page says how to report a problem, how to propose a change, and what
a change needs before it can be merged.

## Reporting a problem

Open an issue and include:

* what you ran (a short script is best), the GeoHawk version or commit, and your Python, Devito
  and operating-system versions;
* what you expected and what happened instead (the full error message, or the numbers that look
  wrong);
* whether it runs on CPU, GPU or under MPI.

A small, self-contained example that reproduces the problem in seconds is the most useful thing
you can send.

## Proposing a change

1. **Sign the contributor agreement first.** Contributions can be merged only after you have
   signed [`CLA.md`](CLA.md) (a copyright-assignment agreement: you assign the copyright in your
   contribution to Linan Xu and receive a broad licence back; GeoHawk stays under
   AGPL-3.0-or-later or another OSI-approved licence). If you write code as part of your job,
   your employer may need to approve it too; the agreement explains how. Send the signed copy
   (handwritten and scanned, or signed electronically) to geohorst.openscience@gmail.com.
2. Open an issue describing the change before writing a large piece of code, so we can agree on
   the approach.
3. Send the change as a pull request (or a patch) against the current main branch.

Maintainers review every change and run the regression suite before it is merged.

## What every change needs

* **Tests.** Every change in behaviour comes with a test that fails without the change and passes
  with it. A numerical change also needs a comparison against an independent reference (an
  analytic solution, a different code path, or a pre-change baseline). Never loosen an existing
  tolerance or delete an existing test to make a change pass.
* **Documentation.** Docstrings and comments follow
  `docs/STYLE_GUIDE_for_docstrings.md` (not in this release): explain the physics
  and the reason for each choice, give units and array shapes, and write so that an
  undergraduate geophysics student can follow. Code, comments and docstrings are in English.
* **Licence header.** Every new source file starts with the line

  ```python
  # SPDX-License-Identifier: AGPL-3.0-or-later
  ```

  followed by the standard GeoHawk notice (copy it from any existing file in `packages/<part>/src/GeoHawk/`).
  Do not add code copied from elsewhere unless its licence is compatible with the AGPL; say where
  it came from in the pull request.
* **Tutorials still run.** If you change a public function, run the tutorials that use it
  (`python packages/<part>/tutorials/<engine>/<name>.py`; each ends with `CHECK ... OK` lines) and the
  static gate `pytest tests/mother_repo_tests/simulations/test_tutorials_t1.py`.

## Where to start reading

New to the code? Work through the tutorials first (the index is `tutorials/README.md`; the words are
explained in `docs/GLOSSARY.md`),
then read `README.md`, then
`docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md` before changing any simulation engine.
