#include "strata/kernels/nemo_moe.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {
constexpr int rows = 11, experts = 512, top_k = 22;
constexpr float scale = 2.5f;

bool check_case(int patch_size, bool normalize) {
    std::vector<float> logits(rows * experts), bias(experts), weights(rows * top_k);
    std::vector<int32_t> ids(rows * top_k), expected_ids(rows * top_k);
    std::vector<float> expected_weights(rows * top_k);
    for (int e = 0; e < experts; ++e) bias[e] = std::cos(e * .157f) * .15f;
    for (int t = 0; t < rows; ++t)
        for (int e = 0; e < experts; ++e)
            logits[t * experts + e] = std::sin(e * .371f + t * .683f) * 4.0f + e * .0001f;

    for (int t = 0; t < rows; ++t) {
        const int first = t - t % patch_size;
        auto score = [&](int row, int e) { return 1.f / (1.f + std::exp(-logits[row * experts + e])); };
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const float sa = score(first, a) + bias[a], sb = score(first, b) + bias[b];
            return sa == sb ? a < b : sa > sb;
        });
        float sum = 0.f;
        for (int j = 0; j < top_k; ++j) sum += score(t, order[j]);
        for (int j = 0; j < top_k; ++j) {
            expected_ids[t * top_k + j] = order[j];
            expected_weights[t * top_k + j] = scale * score(t, order[j]) / (normalize ? sum + 1e-20f : 1.f);
        }
    }

    float *d_logits = nullptr, *d_bias = nullptr, *d_weights = nullptr;
    int32_t* d_ids = nullptr;
    if (cudaMalloc(&d_logits, logits.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_bias, bias.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_weights, weights.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)) != cudaSuccess) return false;
    cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
#ifdef PREFILL_PATCH_BASELINE
    strata::kernels::nemo_router(d_logits, d_bias, d_ids, d_weights, rows, experts, top_k, scale, normalize, nullptr);
#else
    strata::kernels::nemo_router_prefill_patch(d_logits, d_bias, d_ids, d_weights, rows, experts, top_k,
                                               patch_size, scale, normalize, nullptr);
#endif
    const bool ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(weights.data(), d_weights, weights.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_weights); cudaFree(d_ids);
    if (!ok) return false;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != expected_ids[i] || std::fabs(weights[i] - expected_weights[i]) > 1e-5f) {
            std::fprintf(stderr, "patch %d norm %d row %zu rank %zu: got %d %.8f, expected %d %.8f\n",
                         patch_size, normalize, i / top_k, i % top_k, ids[i], weights[i], expected_ids[i], expected_weights[i]);
            return false;
        }
    }
    return true;
}
}

int main() {
    for (int patch : {1, 4, 7, 16}) {
        for (bool normalize : {false, true}) {
            if (!check_case(patch, normalize)) return 1;
            std::printf("patch %d norm %d: matched independent reference\n", patch, normalize);
        }
    }
    return 0;
}
