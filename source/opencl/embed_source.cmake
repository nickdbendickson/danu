# Writes OUT: a C header holding POWF, HEADER and KERNELS as one string,
# as an array of character codes (no limit on string-literal length).
file(READ ${POWF} PW)
file(READ ${HEADER} H)
file(READ ${KERNELS} K)
string(REPLACE "#pragma once" "" PW "${PW}")
string(REPLACE "#pragma once" "" H "${H}")
set(ALL "${PW}\n${H}\n${K}")
file(WRITE ${OUT}.tmp "${ALL}")
file(READ ${OUT}.tmp HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTES "${HEX}")
file(WRITE ${OUT} "// generated from gpu/acc_kernels.h and opencl/acc/opencl_acc_kernels.cl\n")
file(APPEND ${OUT} "static const char danu_opencl_acc_source[] = {${BYTES}0x00};\n")
file(REMOVE ${OUT}.tmp)
