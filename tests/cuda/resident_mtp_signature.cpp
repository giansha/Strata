#include "strata/kernels/nemo_moe.hpp"
#include <cstdint>

// The resident router must accept a multi-token window, just as the normal router does.
void resident_window(const float* logits, const float* bias, const uint8_t* mask,
                     int32_t* ids, float* weights, int64_t tokens) {
    strata::kernels::nemo_router_resident(logits, bias, mask, ids, weights,
                                         tokens, 512, 22, 4, 2.5f, true, nullptr);
}
