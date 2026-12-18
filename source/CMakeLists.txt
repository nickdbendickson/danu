# Danu: modified from LISFLOOD-FP 8.3 (GPL-3.0), 2026-12-08: OpenCL back ends
# (ACC, FV2, DG2) and the FV2 / DG2 devices of gpu/swe.
cmake_minimum_required(VERSION 3.13 FATAL_ERROR)
include(CheckLanguage)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()

project(lisflood-fp)

set(_CONFIG config.default.cmake CACHE FILEPATH "CMake config file")
include(${_CONFIG})

if (NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()


enable_language(CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules)

add_library(lisflood-base INTERFACE)
target_sources(lisflood-base INTERFACE
	boundary.cpp
	ch_flow.cpp
	chkpnt.cpp
	fp_acc.cpp
	gpu/acc_backend.cpp
	fp_flow.cpp
	fp_trent.cpp
	infevap.cpp
	input.cpp
	iterateq.cpp
	output.cpp
	pars.cpp
	por_flow.cpp
	sgc.cpp
	util.cpp
	utility.cpp
	weir_flow.cpp
	lisflood2/DataTypes.cpp
	lisflood2/file_tool.cpp
	lisflood2/lis2_output.cpp
	lisflood2/lisflood_processing.cpp
	lisflood2/sgm_fast.cpp
	lisflood2/windows_ext.cpp
	rain/rain.cpp
	swe/boundary.cpp
	swe/dg2.cpp
	swe/fields.cpp
	swe/flux.cpp
	swe/fv1.cpp
	swe/hll.cpp
	swe/input.cpp
	swe/output.cpp
	swe/stats.cpp
	swe/fv1/modifiedvars.cpp
	swe/dg2/dg2_output.cpp
	swe/dg2/fields.cpp
	swe/dg2/friction.cpp
	swe/dg2/modifiedvars.cpp
	swe/dg2/slope_limiter.cpp
)

add_executable(lisflood)
target_sources(lisflood PRIVATE lisflood.cpp)
target_link_libraries(lisflood PRIVATE lisflood-base)


check_language(CUDA)
if (CMAKE_CUDA_COMPILER)
	enable_language(CUDA)
	set_property(TARGET lisflood PROPERTY CUDA_SEPARABLE_COMPILATION ON)
	
	add_compile_definitions(CUDA THRUST_IGNORE_CUB_VERSION_CHECK)
    
	target_sources(lisflood PRIVATE
		cuda/cuda_boundary.cu
		cuda/cuda_dem.cu
		cuda/cuda_flow.cu
		cuda/cuda_geometry.cu
		cuda/cuda_hll.cu
		cuda/cuda_max_field.cu
		cuda/cuda_rain.cu
		cuda/cuda_sample.cu
		cuda/cuda_simulate.cu
		cuda/cuda_snapshot.cu
		cuda/cuda_solver.cu
		cuda/cuda_stats.cu
		cuda/cuda_unifiedallocator.cu
		cuda/cuda_util.cu
		cuda/ghostraster.cpp
		cuda/io.cpp
		cuda/sample.cpp
		cuda/stats.cpp
		cuda/fv1/cuda_fv1_flow.cu
		cuda/fv1/cuda_fv1_simulate.cu
		cuda/fv1/cuda_fv1_snapshot.cu
		cuda/fv1/cuda_fv1_solver.cu
		cuda/fv2/cuda_fv2_dem.cu
		cuda/fv2/cuda_fv2_flow.cu
		cuda/fv2/cuda_fv2_simulate.cu
		cuda/fv2/cuda_fv2_slope_limit.cu
		cuda/fv2/cuda_fv2_snapshot.cu
		cuda/fv2/cuda_fv2_solver.cu
		cuda/dg2/cuda_dg2_dem.cu
		cuda/dg2/cuda_dg2_flow.cu
		cuda/dg2/cuda_dg2_simulate.cu
		cuda/dg2/cuda_dg2_slope_limit.cu
		cuda/dg2/cuda_dg2_snapshot.cu
		cuda/dg2/cuda_dg2_solver.cu
		cuda/acc/cuda_acc_flow.cu
		cuda/acc/cuda_acc_simulate.cu
		cuda/acc/cuda_acc_snapshot.cu
		cuda/acc/cuda_acc_solver.cu
		cuda/acc/cuda_acc_max.cu
		cuda/acc_nugrid/cuda_acc_nugrid_simulate.cu
		cuda/acc_nugrid/get_num_blocks.cpp
		cuda/acc_nugrid/cuda_utils.cu
		cuda/acc_nugrid/read_gauge_points.cu
		cuda/acc_nugrid/read_point_srcs.cu
		cuda/acc_nugrid/read_bdy_conds.cu
		cuda/acc_nugrid/gen_bdy_morton_codes.cu
		cuda/acc_nugrid/preflag_details.cu
		cuda/acc_nugrid/get_modal_values.cu
		cuda/acc_nugrid/read_raster_file.cpp
		cuda/acc_nugrid/generate_all_morton_codes.cu
		cuda/acc_nugrid/sort_finest_scale_coefficients_z_order.cu
		cuda/acc_nugrid/copy_finest_coefficients.cu
		cuda/acc_nugrid/get_max_scale_coefficients.cu
		cuda/acc_nugrid/preflag_topo.cu
		cuda/acc_nugrid/encode_and_thresh_topo.cu
		cuda/acc_nugrid/get_reg_tree.cu
		cuda/acc_nugrid/reg_new.cu
		cuda/acc_nugrid/project_assem_sol.cu
		cuda/acc_nugrid/reinsert_assem_sol.cu
		cuda/acc_nugrid/traverse_tree_of_sig_details.cu
		cuda/acc_nugrid/reverse_z_order_assembled_solution.cu
		cuda/acc_nugrid/write_reals_to_file.cu
		cuda/acc_nugrid/write_raster_maps.cu
		cuda/acc_nugrid/write_soln_vtk.cu
		cuda/acc_nugrid/reverse_z_order_act_idcs.cu
		cuda/acc_nugrid/get_compaction_flags.cu
		cuda/acc_nugrid/compaction.cu
		cuda/acc_nugrid/count_neighbours.cu
		cuda/acc_nugrid/find_nonuniform_neighbours.cu
		cuda/acc_nugrid/count_interfaces_per_neighbours.cu
		cuda/acc_nugrid/sort_nghbr_assem_sol_row_major.cu
		cuda/acc_nugrid/init_neighbours.cu
		cuda/acc_nugrid/init_interfaces.cu
		cuda/acc_nugrid/find_interfaces.cu
		cuda/acc_nugrid/load_interface_q_vol.cu
		cuda/acc_nugrid/load_neighbour_h.cu
		cuda/acc_nugrid/compute_q.cu
		cuda/acc_nugrid/update_h.cu
		cuda/acc_nugrid/calculate_dt.cu
		cuda/acc_nugrid/get_dt_CFL.cu
		cuda/acc_nugrid/init_h.cu
		cuda/acc_nugrid/init_q.cu
		cuda/acc_nugrid/read_all_bdy_conds.cu
		cuda/acc_nugrid/read_num_stage_points.cpp
		cuda/acc_nugrid/read_num_bdy_cells.cpp
		cuda/acc_nugrid/read_num_point_srcs.cpp
		cuda/acc_nugrid/write_gauge_point_data.cu
		cuda/acc_nugrid/unifiedallocator.cu
		cuda/acc_nugrid/rain.cu
		cuda/acc_nugrid/write_mass_data.cu
		cuda/acc_nugrid/rain_uniform.cu
		cuda/acc_nugrid/update_max.cu
		cuda/acc_nugrid/write_max_maps.cu
		cuda/acc_nugrid/init_max.cu
		cuda/acc_nugrid/write_chkpnt.cu
		cuda/acc_nugrid/read_chkpnt.cu
	)
    
    add_subdirectory(cuda/adaptive)
    
    target_compile_options(lisflood PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)

    
	target_include_directories(lisflood PUBLIC cuda cuda/common)
endif()

 include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Danu: FV2 and DG2 on the shared-kernel devices (CPU, OpenCL, Metal; gpu/swe),
# 2026-12-08. Without CUDA, LF's host-side CUDA output code (io, stats,
# sample, ghostraster) is built for it.
target_sources(lisflood PRIVATE gpu/swe/swe_simulate.cpp gpu/swe/swe_device_cpu.cpp gpu/danu_info.cpp)
if (NOT CMAKE_CUDA_COMPILER)
	target_sources(lisflood PRIVATE cuda/ghostraster.cpp cuda/io.cpp cuda/sample.cpp cuda/stats.cpp)
endif()



add_executable(generateDG2DEM preprocess/generateDG2DEM.cpp)
target_link_libraries(generateDG2DEM PRIVATE lisflood-base)

add_executable(generateDG2start preprocess/generateDG2start.cpp)
target_link_libraries(generateDG2start PRIVATE lisflood-base)

add_executable(DG2downscale postprocess/DG2downscale.cpp)
target_link_libraries(DG2downscale PRIVATE lisflood-base)

# Danu: no fused multiply-add in the CPU solvers, whatever the compiler's default
# (2026-12-14). GCC in ISO mode already does not fuse; Clang's default fuses
# a*b + c within a statement, which on Apple Silicon (FMA in the base
# instruction set) changes the last bit and makes the CPU differ from the
# Linux results and from the GPU kernels, which do not fuse either.
if (NOT MSVC)
	target_compile_options(lisflood-base INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
	target_link_libraries(lisflood-base INTERFACE OpenMP::OpenMP_CXX)
endif()

if (UNIX AND NOT APPLE)
	find_package(NUMA REQUIRED)
	target_include_directories(lisflood-base INTERFACE ${NUMA_INCLUDE_DIRS})
	target_link_libraries(lisflood-base INTERFACE ${NUMA_LIBRARIES})
endif()

# Danu: one NetCDF path on every platform (2026-12-17). Upstream's Windows
# branch pointed at a vendored windep/netCDF4-64 tree and a "DLL's" folder;
# this fork does not ship those bundles, so the branch only added include and
# link paths that are not there and the build merely looked as if it supported
# NetCDF on Windows. find_package(NetCDF) is now the single source of truth
# everywhere: a Windows build (MSYS2/MinGW, as tests/windows_check.ps1 does it)
# either finds a real NetCDF or is configured with _NETCDF 0, which builds
# cleanly without NetCDF output and without the dynamic-rain input that needs it.
if (_NETCDF)
	find_package(NetCDF)
	if (NOT NetCDF_FOUND)
		message(FATAL_ERROR "NetCDF not found: install it (libnetcdf-dev on Ubuntu, "
			"mingw-w64-x86_64-netcdf under MSYS2), or set _NETCDF 0 in the -D_CONFIG "
			"file to build without NetCDF output and dynamic rain.")
	endif()
	target_include_directories(lisflood-base INTERFACE ${NetCDF_INCLUDE_DIRS})
	target_link_libraries(lisflood-base INTERFACE NetCDF::NetCDF)
	target_compile_definitions(lisflood-base INTERFACE _NETCDF=1)
else()
	target_compile_definitions(lisflood-base INTERFACE _NETCDF=0)
endif()

if (CMAKE_BUILD_TYPE MATCHES Debug)
	target_compile_definitions(lisflood-base INTERFACE _DEBUG)
endif()

# Metal GPU back end for FV1 (Apple Silicon)
if (APPLE)
	add_subdirectory(metal)
	if (METAL_ENABLED)
		target_link_libraries(lisflood PRIVATE ${METAL_LIBRARY})
	endif()
endif()

# Danu: OpenCL GPU back end for the ACC solver (2026-12-08), for Intel Arc /
# Iris, AMD, NVIDIA and any OpenCL 1.2 device; off with -DDANU_OPENCL=OFF.
# The kernel source (gpu/danu_powf.h, gpu/acc_kernels.h and
# opencl/acc/opencl_acc_kernels.cl)
# is embedded in the executable and compiled for the device at start-up.
option(DANU_OPENCL "Build the OpenCL back end for ACC when OpenCL is found" ON)
if (DANU_OPENCL)
	find_package(OpenCL)
	if (OpenCL_FOUND)
		set(DANU_CL_SRC_H ${CMAKE_BINARY_DIR}/opencl_acc_source.h)
		add_custom_command(
			OUTPUT ${DANU_CL_SRC_H}
			COMMAND ${CMAKE_COMMAND}
				-DOUT=${DANU_CL_SRC_H}
				-DPOWF=${CMAKE_CURRENT_SOURCE_DIR}/gpu/danu_powf.h
				-DHEADER=${CMAKE_CURRENT_SOURCE_DIR}/gpu/acc_kernels.h
				-DKERNELS=${CMAKE_CURRENT_SOURCE_DIR}/opencl/acc/opencl_acc_kernels.cl
				-P ${CMAKE_CURRENT_SOURCE_DIR}/opencl/embed_source.cmake
			DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gpu/acc_kernels.h
				${CMAKE_CURRENT_SOURCE_DIR}/gpu/danu_powf.h
				${CMAKE_CURRENT_SOURCE_DIR}/opencl/acc/opencl_acc_kernels.cl
				${CMAKE_CURRENT_SOURCE_DIR}/opencl/embed_source.cmake
			COMMENT "Embedding the OpenCL ACC kernels")
		target_sources(lisflood PRIVATE opencl/acc/opencl_acc_backend.cpp ${DANU_CL_SRC_H})
		# FV2 and DG2 (gpu/swe): the shared bodies and the entry points, embedded the same way
		set(DANU_CL_SWE_H ${CMAKE_BINARY_DIR}/opencl_swe_source.h)
		set(DANU_SWE_DEPS
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/danu_powf.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/swe_common.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv2_kernels.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv1_kernels.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv2_dispatch.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/swe_shared.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/dg2_kernels.h
			${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/dg2_dispatch.h
			${CMAKE_CURRENT_SOURCE_DIR}/opencl/swe/opencl_swe_kernels.cl)
		add_custom_command(
			OUTPUT ${DANU_CL_SWE_H}
			COMMAND ${CMAKE_COMMAND}
				-DOUT=${DANU_CL_SWE_H}
				-DPOWF=${CMAKE_CURRENT_SOURCE_DIR}/gpu/danu_powf.h
				-DCOMMON=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/swe_common.h
				-DBODIES=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv2_kernels.h
				-DBODIES2=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/dg2_kernels.h
				-DBODIES3=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv1_kernels.h
				-DSHARED=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/swe_shared.h
				-DDISPATCH=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/fv2_dispatch.h
				-DDISPATCH2=${CMAKE_CURRENT_SOURCE_DIR}/gpu/swe/dg2_dispatch.h
				-DKERNELS=${CMAKE_CURRENT_SOURCE_DIR}/opencl/swe/opencl_swe_kernels.cl
				-P ${CMAKE_CURRENT_SOURCE_DIR}/opencl/embed_swe_source.cmake
			DEPENDS ${DANU_SWE_DEPS} ${CMAKE_CURRENT_SOURCE_DIR}/opencl/embed_swe_source.cmake
			COMMENT "Embedding the OpenCL shallow-water kernels")
		target_sources(lisflood PRIVATE opencl/swe/opencl_swe_device.cpp ${DANU_CL_SWE_H})
		target_include_directories(lisflood PRIVATE ${CMAKE_BINARY_DIR})
		target_link_libraries(lisflood PRIVATE OpenCL::OpenCL)
		target_compile_definitions(lisflood PRIVATE OPENCL_ENABLED)
		message(STATUS "Danu: building the OpenCL back ends for ACC, FV1, FV2 and DG2")
	else()
		message(STATUS "Danu: OpenCL not found; building without the OpenCL back end")
	endif()
endif()

# Danu: link-time optimisation of the CPU solvers (2026-12-13). Results are
# bit-identical (tests/check_backends.sh checks the reference checksums); FV1
# runs about 10 % and ACC about 3 % faster on T05. Off with -DDANU_LTO=OFF; not
# for CUDA, Apple or Windows builds (MinGW loses omp_get_thread_num at link).
option(DANU_LTO "Link-time optimisation of lisflood in Release builds" ON)
if (DANU_LTO AND NOT CMAKE_CUDA_COMPILER AND NOT APPLE AND NOT WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Release")
	include(CheckIPOSupported)
	check_ipo_supported(RESULT DANU_IPO_OK OUTPUT DANU_IPO_MSG LANGUAGES CXX)
	if (DANU_IPO_OK)
		set_property(TARGET lisflood PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
		message(STATUS "Danu: link-time optimisation on")
	endif()
endif()

# Danu: CPU instruction set (2026-12-14). -DDANU_MARCH=native (or x86-64-v3, ...)
# lets the compiler use AVX2 and friends for the CPU solvers. Fused multiply-add
# would change the last bit, which ACC is sensitive to, so contraction stays off
# (the checks in tests/check_backends.sh still pass byte for byte). ACC is about
# 30 % faster on T05; FV1 is unchanged. The binary then needs that CPU.
set(DANU_MARCH "" CACHE STRING "-march for lisflood (native, x86-64-v3, ...); empty: the compiler's default")
if (DANU_MARCH AND NOT MSVC AND NOT APPLE)
	target_compile_options(lisflood PRIVATE -march=${DANU_MARCH} -ffp-contract=off)
	message(STATUS "Danu: -march=${DANU_MARCH} -ffp-contract=off")
endif()
