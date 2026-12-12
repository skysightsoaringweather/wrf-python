# Bounded-memory CAPE and wind profiles

`wrf.cape_3d_max(pres_hpa, tkel, qv, height, block_rows=16)` returns the vertical maximum of the existing all-parcel 3D CAPE calculation. It does not change the parcel choice to surface, mixed-layer, or most-unstable 2D CAPE. The shared Fortran core retains the existing arithmetic, skips missing parcel results, and retains the valid zero for the top parcel. The result has the pressure dtype and default CAPE masking convention. The original `cape_3d` and `cape_2d` APIs remain available and unchanged.

`wrf.cape_cin_3d_max(pres_hpa, tkel, qv, height, block_rows=16)` returns `(cape, cin)`: the same maximum CAPE and the CIN of the parcel that sets it. The CIN equals the `cape_3d` CIN at the level of maximum CAPE, with its conventions: positive magnitudes, zero when only the top parcel is valid, and missing when the maximum CAPE is below 100 J/kg. Equal maxima resolve to the highest parcel. `cape_3d_max` and its kernel are unchanged.

Inputs must be nonempty float32/float64 `(level, y, x)` arrays for one grid with no missing/nonfinite values. Either vertical order and strided arrays are supported. Terrain and surface pressure are not dependencies of the all-parcel algorithm. The wrapper converts only one row block to double precision at a time; Fortran returns one CAPE value per column, without full CAPE or CIN volumes. New API calls serialize access to the existing fixed-unit pseudoadiabat file reader while retaining native OpenMP parallelism.

`wrf.interplevel_uvw(u, v, w, height, levels, out=None, block_rows=16)` shares one bracket search and double-precision interpolation weights across three collocated components. Output is a tuple of `(len(levels), y, x)` arrays, with NaNs for missing values. Supplying three writable output buffers fills them directly, including strided destinations; buffers must not overlap inputs or each other. Each component retains its dtype.

Both interpolation APIs require at least two model levels and scan from the last vertical index toward the first. A column with distinct, finite bottom and top heights establishes the grid's vertical order. If no column has a distinct pair at both endpoints, the search compares the first and last finite heights in each column. It uses the distinct pair spanning the most model indices, taking the first column in grid order on ties. The first exact height or enclosing pair in that order wins. In an inversion, a pair encountered earlier can take precedence over a later exact height. An exact match reads only the selected sample. Masked heights cannot match or form a pair, and a masked wind component at a selected sample produces a missing result for that component.

Regression commands:

```sh
python -m unittest discover -s test -p test_cape.py -v
python -m unittest discover -s test -p test_memory_kernels.py -v
```

The memory suite compares against the established public APIs for float32/64, one/four OpenMP threads, several row-block sizes, reversed/strided arrays, and edge cases. The existing CAPE fixtures additionally guard against regressions shared by the full and maximum-only paths. Tested with Python 3.12 / NumPy 1.26 and the forecast image's Python 3.14 / NumPy 2.3 runtimes.
