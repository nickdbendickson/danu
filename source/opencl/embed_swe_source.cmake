# Danu (GPL-3.0), 2026-12-08. Writes OUT: a C header holding the OpenCL source
# of the shallow-water kernels as one string: POWF, COMMON, BODIES, BODIES2, BODIES3 (FV1),
# SHARED, DISPATCH, DISPATCH2 (the shared headers, without their #pragma once
# and local #include lines, which the OpenCL compiler cannot resolve) and
# KERNELS, as character codes.
set(ALL "")
foreach(F ${POWF} ${COMMON} ${BODIES} ${BODIES2} ${BODIES3} ${SHARED} ${DISPATCH} ${DISPATCH2} ${KERNELS})
	file(READ ${F} T)
	string(REPLACE "#pragma once" "" T "${T}")
	string(REGEX REPLACE "#include \"[^\"]*\"" "" T "${T}")
	set(ALL "${ALL}\n${T}")
endforeach()
file(WRITE ${OUT}.tmp "${ALL}")
file(READ ${OUT}.tmp HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTES "${HEX}")
file(WRITE ${OUT} "// generated from gpu/swe/*.h and opencl/swe/opencl_swe_kernels.cl\n")
file(APPEND ${OUT} "static const char danu_opencl_swe_source[] = {${BYTES}0x00};\n")
file(REMOVE ${OUT}.tmp)
