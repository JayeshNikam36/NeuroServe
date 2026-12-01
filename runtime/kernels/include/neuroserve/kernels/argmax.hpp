#pragma once
// The greedy choice of each row of logits on the GPU (Day 61, docs/prefill-attention.md), so a
// pass sends back one token per sequence instead of a row of logits.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace neuroserve::kernels {

// out[r] = the id of row r's largest logit, ties to the lowest id (the host loop it replaces:
// "strictly greater" over ascending ids). NaN is never chosen; a row of nothing but NaN or -inf
// gives 0. logits: [rows, vocab] FP16; out: [rows] on the device. Asynchronous on `stream`.
void argmax_first_rows(const __half* logits, int rows, int vocab, int* out, cudaStream_t stream);

}  // namespace neuroserve::kernels
