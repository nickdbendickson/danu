// Danu (GPL-3.0), 2026-12-13: `lisflood -devices`.
#pragma once

// Prints every OpenCL device with what Danu can do on it; returns 0.
int danu_print_devices();

#ifdef METAL_ENABLED
// metal/swe/metal_swe_device.mm
void danu_metal_print_info();
#endif
