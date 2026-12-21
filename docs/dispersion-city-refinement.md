# Third city refinement check

The unchanged Johanneberg point-source scenario was solved at an additional
8.333 m target size. It used the same 1 mg/s test release, 20 m kernel width,
physical parameters, source file and numerical implementation as the two
earlier cases. Wind and transport were recomputed on the new mesh.

| Target size | Tetrahedra | End-to-end time |
| --- | ---: | ---: |
| 25 m | 18,537 | 278 s |
| 12.5 m | 44,834 | 589 s |
| 8.333 m | 120,166 | 1,967 s |

The new run used one MPI rank and one numerical thread. Peak process memory
was 8,007,316 KiB (about 7.64 GiB). The wind and transport phases each took about
15 minutes; source normalization took about 150 seconds. All existing numerical
acceptance checks passed. Integrated source was 1e-6 kg/s to quadrature accuracy,
the global budget defect was about 8.5e-22, concentration remained nonnegative,
and the independent open-moment relative error was about 5.5e-7.

A 6.25 m mesh with 269,353 tetrahedra was also prepared and retained. It was not
solved. The intermediate 8.333 m case was selected to assess the refinement trend
before a substantially more expensive solve.

## Comparison and interpretation

All three solutions were evaluated on the same common-fluid points. Four
sampling grids check sensitivity of the comparison itself. On the finest
81 × 81 × 33 grid, 181,135 samples lie inside all three domains.

| Comparison | Relative concentration sample-L2 change |
| --- | ---: |
| 25 → 12.5 m | 16.55% |
| 12.5 → 8.333 m | 14.43% |

The latest difference was 14.25% on the preceding 61 × 61 × 25 grid. Thus the
comparison changes by about 0.18 percentage points, or 1.26% of the metric, on
the last sampling refinement. The substantial solution change is not explained
by this sampling-grid choice. Within 40 m of the source the latest change is
15.93%.

The refinement steps are unequal: a factor of two followed by a factor of 1.5.
The latest absolute field-change norm is about 96.4% of the preceding one.
This is only weak contraction, and no formal convergence order or extrapolated
error bound is claimed. **Quantitative city mesh convergence remains unresolved.**

Geometry is remeshed at each level. Fluid volume changes from about 4,170,568 to
4,164,066 to 4,162,395 m³; the latest volume difference is about 0.040%.
Boundary-marker sets match. In the source neighbourhood, volume-weighted median
cell diameter decreases from 21.19 to 12.91 to 8.71 m. These checks confirm real
local refinement but do not separate geometry, wind, closure and scalar errors.

The follow-up [fixed-geometry study](dispersion-city-separation.md) separates
transport and wind/closure changes on a controlled local refinement. It saves
full higher-order wind checkpoints; native wind previews alone are insufficient.
The controlled result is distinct from the nonnested global comparisons above.

## Reproduction and evidence

The new case ran through the public dataset verification entry point:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.dispersion_city_study \
        --emissions output/verification/dispersion-city/point-scenario.json \
        --h 8.333333333333334 \
        --mesh-path output/verification/dispersion-city/city-h8p333.dtcc \
        --output output/verification/dispersion-refinement/h8p333

Compare the saved packages with:

    python -m tools.verification.dispersion_city_refinement \
        --packages \
        output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg \
        output/verification/dispersion-city/inventory-h12p5/dispersion.dtccpkg \
        output/verification/dispersion-refinement/h8p333/dispersion.dtccpkg

The comparison rejects changed sources/physics, inconsistent units/background,
and repeated meshes. It records actual cell sizes, volumes, source normalization
and common-grid samples. The [validation record](validation/dispersion-city-refinement.json)
pins the executed inputs, implementation, package hashes and results.

These are assumed-emission numerical scenarios, with no observed concentration
validation. No numerical solver code or acceptance tolerances changed for this
study.
