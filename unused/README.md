# Quarantined / unused source

Files kept for history but **not** built. Nothing under this tree is listed
in `source/CMakeLists.txt` or any subdirectory CMakeLists.

## `swe/dg2new.{h,cpp}`

Alternate CPU DG2 solver (`dg2new::DG2Solver`). Upstream left it out of the
CMake sources and commented out the only call site in `lisflood.cpp`; Danu
keeps the live path `swe/dg2.cpp` (`dg2::solve`). Restoring it means moving
these files back under `source/swe/`, adding them to `lisflood-base` in
CMake, and wiring the call site again.
