#include <aie_api/aie.hpp>

extern "C"
void vadd_kernel(
    bfloat16* in0,
    bfloat16* in1,
    bfloat16* out
) {
    for (int i = 0; i < 1024; i++) {
        out[i] = in0[i] + in1[i];
    }
}
