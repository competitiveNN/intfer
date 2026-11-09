#include "intfer/sampling/topk.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <vector>

namespace intfer::sampling {

std::vector<std::pair<uint32_t, float>> topk(const float* logits,
                                              uint32_t vocab_size,
                                              uint32_t k) {
  if (vocab_size == 0) {
    return {};
  }
  if (logits == nullptr) {
    throw std::invalid_argument("topk: null logits buffer");
  }
  if (k == 0) {
    return {};
  }

  // Clamp k to vocab_size.
  uint32_t kk = (k > vocab_size) ? vocab_size : k;

  // Min-heap of (value, index). We keep the k largest values; the heap top
  // is the smallest of those k, so any new value larger than the top
  // displaces it.
  using Entry = std::pair<float, uint32_t>;
  // Min-heap: top = smallest value among the k largest kept so far.
  // For equal values, top = highest index (so a lower-index tie displaces it).
  auto cmp = [](const Entry& a, const Entry& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  std::priority_queue<Entry, std::vector<Entry>, decltype(cmp)> heap(cmp);

  for (uint32_t i = 0; i < vocab_size; ++i) {
    float v = logits[i];

    // Treat NaN as -inf so it never displaces a real value.
    if (std::isnan(v)) {
      v = -INFINITY;
    }

    if (static_cast<uint32_t>(heap.size()) < kk) {
      heap.push({v, i});
    } else if (v > heap.top().first ||
               (v == heap.top().first && i < heap.top().second)) {
      heap.pop();
      heap.push({v, i});
    }
  }

  // Extract from heap (smallest first), then reverse for descending order.
  std::vector<std::pair<uint32_t, float>> result;
  result.reserve(heap.size());
  while (!heap.empty()) {
    auto e = heap.top();
    heap.pop();
    // Store as (index, value).
    result.emplace_back(e.second, e.first);
  }
  std::reverse(result.begin(), result.end());

  return result;
}

} // namespace intfer::sampling
