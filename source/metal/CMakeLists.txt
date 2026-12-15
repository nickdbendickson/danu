# Metal GPU back ends: FV1 (LF 8.3), the ACC dense loops, FV2 and DG2 (Danu)
# Danu: modified from LISFLOOD-FP 8.3 (GPL-3.0), 2026-12-08.

find_library(METAL_FRAMEWORK Metal)
find_library(FOUNDATION_FRAMEWORK Foundation)

if(METAL_FRAMEWORK AND FOUNDATION_FRAMEWORK)
    # The kernels are compiled to a metallib next to the executable, which loads
    # it at run time. -fno-fast-math keeps the GPU arithmetic identical to the
    # CPU solver's, so the verification cases are bit-for-bit reproducible.
    set(METALLIB ${CMAKE_BINARY_DIR}/metal_fv1_kernels.metallib)
    add_custom_command(
        OUTPUT ${METALLIB}
        COMMAND xcrun -sdk macosx metal -fno-fast-math
                -c ${CMAKE_CURRENT_SOURCE_DIR}/fv1/metal_fv1_kernels.metal
                -o ${CMAKE_BINARY_DIR}/metal_fv1_kernels.air
        COMMAND xcrun -sdk macosx metallib ${CMAKE_BINARY_DIR}/metal_fv1_kernels.air
                -o ${METALLIB}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fv1/metal_fv1_kernels.metal
        COMMENT "Compiling Metal FV1 kernels")
    # Danu: Metal kernels for the ACC solver's dense loops (2026-12-08); they
    # include the shared bodies in gpu/acc_kernels.h.
    set(METALLIB_ACC ${CMAKE_BINARY_DIR}/metal_acc_kernels.metallib)
    add_custom_command(
        OUTPUT ${METALLIB_ACC}
        COMMAND xcrun -sdk macosx metal -fno-fast-math
                -I ${CMAKE_SOURCE_DIR}/gpu
                -c ${CMAKE_CURRENT_SOURCE_DIR}/acc/metal_acc_kernels.metal
                -o ${CMAKE_BINARY_DIR}/metal_acc_kernels.air
        COMMAND xcrun -sdk macosx metallib ${CMAKE_BINARY_DIR}/metal_acc_kernels.air
                -o ${METALLIB_ACC}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/acc/metal_acc_kernels.metal
                ${CMAKE_SOURCE_DIR}/gpu/acc_kernels.h
        COMMENT "Compiling Metal ACC kernels")
    # Danu: the shallow-water kernels (FV2, DG2) on the shared bodies in
    # gpu/swe (2026-12-08)
    set(METALLIB_SWE ${CMAKE_BINARY_DIR}/metal_swe_kernels.metallib)
    add_custom_command(
        OUTPUT ${METALLIB_SWE}
        COMMAND xcrun -sdk macosx metal -fno-fast-math
                -I ${CMAKE_SOURCE_DIR}/gpu
                -c ${CMAKE_CURRENT_SOURCE_DIR}/swe/metal_swe_kernels.metal
                -o ${CMAKE_BINARY_DIR}/metal_swe_kernels.air
        COMMAND xcrun -sdk macosx metallib ${CMAKE_BINARY_DIR}/metal_swe_kernels.air
                -o ${METALLIB_SWE}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/swe/metal_swe_kernels.metal
                ${CMAKE_SOURCE_DIR}/gpu/swe/swe_common.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/fv2_kernels.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/fv1_kernels.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/fv2_dispatch.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/swe_shared.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/dg2_kernels.h
                ${CMAKE_SOURCE_DIR}/gpu/swe/dg2_dispatch.h
        COMMENT "Compiling Metal shallow-water kernels")
    add_custom_target(metal_shaders DEPENDS ${METALLIB} ${METALLIB_ACC} ${METALLIB_SWE})
    # The three metallibs must sit next to the lisflood executable at run time
    # (metal_swe_device.mm / metal_*_backend load them from the exe directory).
    # The build writes them into CMAKE_BINARY_DIR beside lisflood, and
    # release.yml packages build/*.metallib with the binary. If an install(TARGETS
    # lisflood ...) rule is ever added, it must also install these .metallib files
    # into the same directory. Danu 2026-12-15.

    add_library(lisflood-metal STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/metal_integrate.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fv1/metal_fv1_simulate.mm
        ${CMAKE_CURRENT_SOURCE_DIR}/acc/metal_acc_backend.mm
        ${CMAKE_CURRENT_SOURCE_DIR}/swe/metal_swe_device.mm)
    add_dependencies(lisflood-metal metal_shaders)
    target_include_directories(lisflood-metal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
    target_link_libraries(lisflood-metal PUBLIC ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK} lisflood-base)
    target_compile_options(lisflood-metal PRIVATE -fobjc-arc)
    target_compile_definitions(lisflood-metal PUBLIC METAL_ENABLED)

    set(METAL_ENABLED TRUE PARENT_SCOPE)
    set(METAL_LIBRARY lisflood-metal PARENT_SCOPE)
else()
    message(WARNING "Metal framework not found: building without the Metal back end")
endif()
