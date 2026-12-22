# Reproducing the CG2026 paper

Scripts and notebooks that reproduce the figures and tables of

> L. Xu, J. Irving and K. Holliger, *GeoHawk: Automated and Scalable 3D FDTD Modeling and Post-Stack
> Reverse-Time Migration for Ground-Penetrating Radar Based on the Devito DSL*, Computers & Geosciences.

The paper's numbers were measured on the UNIL Curnagl HPC cluster.

## Manuscript sections and reproduction files

Use the **Paper** column to find a result. File names, stored result keys and
outputs from the archived v0.3.0 runs retain their original identifiers so
existing commands and data paths still work. In those saved outputs, the
six-component plot is now Figure S1, plots numbered 6 through 17 correspond
to main-text Figures 5 through 16, and plot 18 is Figure A.1. GPU ceilings
and synthetic costs are now Tables B.1 and 4, respectively. For the archived
dataset README, use Figure 15 for the model and Figure 16 for the survey
data and migration slices.

Appendix C contains code excerpts. Listing C.1 illustrates construction of
the Maxwell operator used in Section 3.2, and Listing C.2 shows the API used
in Section 3.3. For a runnable example, see [the shared-interface script](S2_shared_interface.py).

| Script or notebook | Paper | Hardware | Runtime |
|---|---|---|---|
| `3_2_storage_layouts` | Section 3.2, Table 2 | Quadro RTX 8000 (48 GB, minimum 40 GB required) | ~15 min |
| `4_1_symmetry_dimensional` | Section 4.1 and Supplementary Section S3.4, Figure S1 | GPU, 16 GB | ~10 min |
| `4_2_accuracy_convergence` | Section 4.1 and Supplementary Sections S3.1–S3.3, Figures 5 and 6 | 48 CPU cores, 400 GB RAM | ~15 min |
| `4_3_crossval_gprmax` | Section 4.2 and Supplementary Section S4, Figure 5 (input traces) | GPU, 8 GB; gprMax 4.0.0 | ~10 min |
| `4_4_cpml` | Section 4.3 and Supplementary Section S5, Figures 7 and 8 | GPU, 16 GB | ~1 h |
| `4_5_flat_reflector_rtm` | Section 4.4, Figure 9 | GPU, 4 GB | < 2 min |
| `5_1_roofline` | Section 5.1 and Appendix B, Table B.1, Figure 10 | SLURM cluster (RTX 8000, A100, H100) | ~45 min per GPU job |
| `5_2_gprmax_comparison` | Section 5.2, Figures 11 and 12 | SLURM cluster | ~4 h GPU time per GPU |
| `5_3_scaling` (`.py` only) | Section 5.3, Figures 13 and 14 | SLURM cluster, up to 6 GPUs | 5-30 min per job |
| `6_synthetic_rtm` | Section 6, Figures 15 and 16 (migration slices), Table 4 | GPU, 24 GB; 32 GB RAM | ~8 min on an H100 |
| `6_synthetic_fig17.py` | Section 6, Figure 16 (four-panel plot) | CPU | ~1 min |
| `A_rtm_choices` | Appendix A, Figure A.1 | GPU, 24 GB; 32 GB RAM | ~26 min |
| `S2_shared_interface` | Supplementary Section S2, Listing S1 | GPU, 4 GB | ~3 min |
| `S4_gprmax_source_timing` | Supplementary Section S4, Figure S2 | CPU | < 1 min |

Each notebook starts with a hardware check: on a machine that does not meet its requirements it stops
and names the hardware it needs. Each `.ipynb` is shipped executed; its source is the `.py` file of
the same name.

## Running

Install GeoHawk first (see the README at the top of this package), add the notebook runner with
`pip install nbformat nbclient ipykernel`, then, from this folder:

```bash
python make_notebook.py 4_5_flat_reflector_rtm.py     # writes 4_5_flat_reflector_rtm.ipynb
```

Outputs go to `out/<notebook>/`.

The cluster drivers (`5_1`, `5_2`, `5_3`) submit SLURM jobs with the scripts in `cluster/`, from
this folder. Every job reads its site settings from `cluster/site_curnagl.env` (the values used on
Curnagl, as a worked example): copy it, edit the paths for your cluster and pass your copy as
`SITE_ENV=/path/to/your.env`; set the SLURM account and partitions in the scripts. Any notebook can
also run as a single job, for example
`sbatch -p gpu --gres=gpu:1 --export=ALL,NB=4_5_flat_reflector_rtm cluster/run_notebook_curnagl.sbatch`.

`5_2_gprmax_comparison` can redraw Figures 11 and 12 from the paper's own timings without a GPU:
`CG2026_5_2_RUN=shipped python make_notebook.py 5_2_gprmax_comparison.py` (the default, `new`,
submits new jobs; `resume` waits for the jobs of an interrupted run).

## Data for Section 6 and Appendix A

The synthetic GPR survey (13,225 traces) and its model are on Zenodo,
DOI [10.5281/zenodo.24534734](https://doi.org/10.5281/zenodo.24534734). Unpack it into
`cavity_gpr_data/` next to the notebooks, or set `CG2026_DATA_DIR` to its folder:

    cavity_gpr_data/data/shot_00000.npz ... shot_13224.npz
    cavity_gpr_data/model/eps_r.npz
    cavity_gpr_data/direct_wave_air.npy

The forward modelling of the survey takes several GPU-days and is not run by the notebooks; its
script ships as `6_synthetic_acquire_data.py`. The 475 MB migrated images go to `CG2026_IMAGE_DIR`
(default `out/<notebook>/`).
