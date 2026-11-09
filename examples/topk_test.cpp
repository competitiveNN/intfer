#include "intfer/sampling/topk.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

// ---- Reference: brute-force partial sort over full vocab ----
static std::vector<std::pair<uint32_t, float>> ref_topk(
    const float* logits, uint32_t vocab_size, uint32_t k) {
  std::vector<std::pair<float, uint32_t>> all(vocab_size);
  for (uint32_t i = 0; i < vocab_size; ++i) all[i] = {logits[i], i};
  std::partial_sort(all.begin(), all.begin() + std::min(k, vocab_size), all.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second; // ties: lower index first
                    });
  std::vector<std::pair<uint32_t, float>> out;
  uint32_t n = std::min(k, vocab_size);
  out.reserve(n);
  for (uint32_t i = 0; i < n; ++i) out.emplace_back(all[i].second, all[i].first);
  return out;
}

void test_basic_ordering() {
  std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 3);
  assert(res.size() == 3);
  assert(res[0].first == 1 && res[0].second == 5.0f);
  assert(res[1].first == 4 && res[1].second == 4.0f);
  assert(res[2].first == 2 && res[2].second == 3.0f);
  std::printf("test_basic_ordering PASSED\n");
}

void test_k_equals_vocab() {
  std::vector<float> logits = {10.0f, 3.0f, 7.0f, 1.0f, 5.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), logits.size());
  assert(res.size() == 5);
  // Full sort descending
  assert(res[0].first == 0 && res[0].second == 10.0f);
  assert(res[1].first == 2 && res[1].second == 7.0f);
  assert(res[2].first == 4 && res[2].second == 5.0f);
  assert(res[3].first == 1 && res[3].second == 3.0f);
  assert(res[4].first == 3 && res[4].second == 1.0f);
  std::printf("test_k_equals_vocab PASSED\n");
}

void test_k_zero() {
  std::vector<float> logits = {1.0f, 2.0f, 3.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 0);
  assert(res.empty());
  std::printf("test_k_zero PASSED\n");
}

void test_k_greater_than_vocab() {
  std::vector<float> logits = {1.0f, 2.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 10);
  assert(res.size() == 2); // clamped to vocab_size
  std::printf("test_k_greater_than_vocab PASSED\n");
}

void test_empty_vocab() {
  auto res = intfer::sampling::topk(nullptr, 0, 5);
  assert(res.empty());
  std::printf("test_empty_vocab PASSED\n");
}

void test_null_with_zero_vocab_no_throw() {
  // vocab_size == 0 should return early before dereferencing logits
  auto res = intfer::sampling::topk(nullptr, 0, 5);
  assert(res.empty());
  std::printf("test_null_with_zero_vocab_no_throw PASSED\n");
}

void test_nan_exclusion() {
  std::vector<float> logits = {NAN, 10.0f, NAN, 5.0f, 3.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 3);
  assert(res.size() == 3);
  assert(res[0].first == 1 && res[0].second == 10.0f);
  assert(res[1].first == 3 && res[1].second == 5.0f);
  assert(res[2].first == 4 && res[2].second == 3.0f);
  std::printf("test_nan_exclusion PASSED\n");
}

void test_inf_handling() {
  std::vector<float> logits = {INFINITY, -INFINITY, 5.0f, NAN, 1.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 3);
  assert(res.size() == 3);
  // +inf should be included (largest), then 5.0f, then 1.0f
  assert(res[0].first == 0 && res[0].second == INFINITY);
  assert(res[1].first == 2 && res[1].second == 5.0f);
  assert(res[2].first == 4 && res[2].second == 1.0f);
  std::printf("test_inf_handling PASSED\n");
}

void test_tie_breaking_lower_index_first() {
  std::vector<float> logits = {5.0f, 5.0f, 5.0f, 5.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 4);
  assert(res.size() == 4);
  assert(res[0].first == 0);
  assert(res[1].first == 1);
  assert(res[2].first == 2);
  assert(res[3].first == 3);
  std::printf("test_tie_breaking PASSED\n");
}

void test_all_negatives() {
  std::vector<float> logits = {-5.0f, -1.0f, -3.0f, -2.0f, -4.0f};
  auto res = intfer::sampling::topk(logits.data(), logits.size(), 3);
  assert(res.size() == 3);
  assert(res[0].first == 1 && res[0].second == -1.0f);
  assert(res[1].first == 3 && res[1].second == -2.0f);
  assert(res[2].first == 2 && res[2].second == -3.0f);
  std::printf("test_all_negatives PASSED\n");
}

void test_matches_reference() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  for (int trial = 0; trial < 50; ++trial) {
    uint32_t vocab = 1 + (rng() % 1000);
    uint32_t k = 1 + (rng() % (vocab + 2)); // sometimes k > vocab
    std::vector<float> logits(vocab);
    for (auto& v : logits) v = dist(rng);
    auto mine = intfer::sampling::topk(logits.data(), vocab, k);
    auto ref = ref_topk(logits.data(), vocab, k);
    assert(mine.size() == ref.size());
    for (size_t i = 0; i < mine.size(); ++i) {
      assert(mine[i].first == ref[i].first);
      if (std::isnan(mine[i].second)) {
        assert(std::isnan(ref[i].second));
      } else {
        assert(std::abs(mine[i].second - ref[i].second) < 1e-5f);
      }
    }
  }
  std::printf("test_matches_reference PASSED (50 randomized trials)\n");
}

int main() {
  std::printf("Running topk unit tests...\n");
  test_basic_ordering();
  test_k_equals_vocab();
  test_k_zero();
  test_k_greater_than_vocab();
  test_empty_vocab();
  test_null_with_zero_vocab_no_throw();
  test_nan_exclusion();
  test_inf_handling();
  test_tie_breaking_lower_index_first();
  test_all_negatives();
  test_matches_reference();
  std::printf("ALL TOPK TESTS PASSED SUCCESSFULLY.\n");
  return 0;
}
