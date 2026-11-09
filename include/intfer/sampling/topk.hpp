#ifndef INTFER_SAMPLING_TOPK_HPP
#define INTFER_SAMPLING_TOPK_HPP

#include <cstdint>
#include <vector>
#include <utility>

namespace intfer::sampling {

// Heap-based top-k selection over logits. Avoids full sort over the entire
// vocabulary (248320 entries for Qwen 3.8 27B). Returns the top-k (index,
// value) pairs sorted descending by value. Ties broken by lower index.
// NaN / +inf / -inf values are treated as -inf (excluded unless k forces
// inclusion). Caller supplies the logits buffer (FP32) and its length.
std::vector<std::pair<uint32_t, float>> topk(const float* logits,
                                              uint32_t vocab_size,
                                              uint32_t k);

} // namespace intfer::sampling

#endif // INTFER_SAMPLING_TOPK_HPP
