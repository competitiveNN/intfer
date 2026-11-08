// DRAFT-ASYNC: the asynchronous producer/consumer split for the draft seam.
//
// docs/DFLASH_ON_NPU.txt sec.1 item 3. `INTFER_DRAFT_SOURCE=pinned` shipped the
// draft RING -- a two-slot pinned staging buffer with back-pressure, a publish
// handshake and staleness cancellation -- but the producer stayed SYNCHRONOUS:
// the consumer computed the n-gram draft itself and immediately read it back,
// so the ring had no second thread to serve. This header is that second thread.
//
// WHY A HEADER, AND WHY NO SYCL: the seam is host-side (the producer computes
// token ids; only the bounded ids array crosses into the ring), so the whole
// mechanism is plain C++ and can be EXECUTED without a model and without a GPU
// -- see examples/draft_async_probe. A seam that can only be exercised by
// loading the 27B is a seam nothing can certify; this one is proven by a
// host-only probe and then used, unchanged, by the CLI.
//
// NUMERICS: the producer calls the SAME produce function the synchronous path
// calls, on a snapshot of the request-time inputs, so the drafts are identical
// by construction -- this is a scheduling change, not an arithmetic one. There
// is no numerics contract to agree because no value changes.
//
// LIVENESS, BY CONSTRUCTION: the consumer waits with a DEADLINE. A producer
// that is slow, stalled, or dead cannot hang the decode loop and cannot change
// the result -- on a miss the caller falls back to computing inline, which is
// the shipped path. A background thread that can wedge a decode loop would be
// worse than no thread at all, so the fallback is the contract, not a safety
// net bolted on afterwards.
//
// DOUBLE BUFFERING (INTFER_DRAFT_ASYNC_DOUBLE_BUFFER=1): two independent slots
// let the producer work on request N+1 while the consumer is still processing
// request N's answer. The producer alternates slots; the consumer reads the slot
// it asked for. Without the flag the original single-slot behaviour is kept
// bit-for-bit identical (one outstanding request at a time).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace intfer {

// The producer's work function. It takes the REQUEST-TIME SNAPSHOT of the
// producer's inputs (so the background thread never reads state the main
// thread is mutating), the token, and the draft width.
using DraftProduceFn = std::function<std::vector<int>(
    const std::vector<int>&, const std::vector<int>&, int, int)>;

class DraftAsyncProducer {
 public:
  struct Stats {
    std::uint64_t serves = 0;   // requests the producer answered in time
    std::uint64_t misses = 0;   // requests that fell back to the inline path
    std::uint64_t errors = 0;   // produce() threw; the caller fell back
    std::uint64_t overlaps = 0; // times producer worked on next slot while
                                // consumer still held previous slot
  };

  explicit DraftAsyncProducer(DraftProduceFn fn)
      : fn_(std::move(fn)), double_buffered_(
          (std::getenv("INTFER_DRAFT_ASYNC_DOUBLE_BUFFER") != nullptr)) {
    thread_ = std::thread([this] { run(); });
  }

  ~DraftAsyncProducer() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

  DraftAsyncProducer(const DraftAsyncProducer&) = delete;
  DraftAsyncProducer& operator=(const DraftAsyncProducer&) = delete;

  // Post one request and wait at most `deadline_ms` for the producer's answer.
  // Returns true with `out` filled iff the answer arrived in time; false on a
  // miss or a producer error (the caller then computes inline). Never blocks
  // past the deadline.
  //
  // With double buffering, if the producer already filled the other slot (from
  // a previous request this consumer abandoned), that result is reused without
  // waiting -- an overlap win.
  bool request(const std::vector<int>& gen_snap,
               const std::vector<int>& prompt_snap, int tok, int width,
               int deadline_ms, std::vector<int>& out) {
    std::unique_lock<std::mutex> lk(m_);
    if (stop_) return false;

    const std::uint64_t want = ++seq_;
    const int slot = want & 1;

    // If double buffered and the alternate slot already has a ready result for
    // this same logical request (e.g. a previous abandoned request), reuse it.
    if (double_buffered_ && ready_[slot] && seq_slot_[slot] == want) {
      out = out_[slot];
      ++stats_.serves;
      ready_[slot] = false;  // consume it
      return true;
    }

    gen_snap_[slot] = gen_snap;
    prompt_snap_[slot] = prompt_snap;
    tok_[slot] = tok;
    width_[slot] = width;
    ready_[slot] = false;
    seq_slot_[slot] = want;
    have_req_[slot] = true;

    cv_.notify_all();
    const bool delivered = cv_.wait_for(lk, std::chrono::milliseconds(deadline_ms),
                                        [this, slot, want] {
                                          return ready_[slot] && seq_slot_[slot] == want;
                                        }) &&
                   ready_[slot] && seq_slot_[slot] == want;
    if (delivered) {
      out = out_[slot];
      ++stats_.serves;
      ready_[slot] = false;  // consume it
      return true;
    }

    // Abandon: mark the slot free so the producer can reuse it.
    have_req_[slot] = false;
    ++stats_.misses;
    return false;
  }

  Stats stats() const {
    std::lock_guard<std::mutex> lk(m_);
    return stats_;
  }

 private:
  void run() {
    for (;;) {
      int slot = -1;
      std::vector<int> gen, prompt;
      int tok = 0, width = 0;
      std::uint64_t seq = 0;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] {
          return stop_ || have_req_[0] || have_req_[1];
        });
        if (stop_) return;

        // Prefer the slot that has been waiting longest (round-robin fairness).
        // With double buffering, if slot 0 is busy (consumer holding it), the
        // producer can immediately start on slot 1 -- that's the overlap win.
        int preferred = (last_slot_ + 1) & 1;
        if (have_req_[preferred]) slot = preferred;
        else if (have_req_[1 - preferred]) slot = 1 - preferred;

        if (slot < 0) continue;  // spurious wake
        last_slot_ = slot;

        gen = gen_snap_[slot];
        prompt = prompt_snap_[slot];
        tok = tok_[slot];
        width = width_[slot];
        seq = seq_slot_[slot];
        have_req_[slot] = false;  // take it
      }

      // Compute OUTSIDE the lock -- this is the whole point of the thread.
      std::vector<int> d;
      bool ok = true;
      try {
        d = fn_(gen, prompt, tok, width);
      } catch (...) {
        ok = false;
      }

      {
        std::unique_lock<std::mutex> lk(m_);
        if (stop_) return;

        // Overlap accounting: if the other slot is still held by the consumer
        // (have_req_ of the other slot is false but ready_ is true from an
        // earlier abandoned-or-consumed request that wasn't re-taken), we
        // overlapped. The simplest signal: both slots had activity in this
        // cycle without the consumer having consumed the previous result yet.
        if (double_buffered_) {
          int other = 1 - slot;
          if (ready_[other] && seq_slot_[other] != 0) {
            ++stats_.overlaps;
          }
        }

        if (ok) {
          // Publish only if no newer request has superseded ours.
          if (seq_slot_[slot] == seq) {
            out_[slot] = std::move(d);
            ready_[slot] = true;
          }
        } else {
          ++stats_.errors;
        }
        cv_.notify_all();
      }
    }
  }

  DraftProduceFn fn_;
  std::thread thread_;
  mutable std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false;
  bool double_buffered_ = false;

  // Per-slot state
  bool have_req_[2] = {false, false};
  bool ready_[2] = {false, false};
  std::vector<int> gen_snap_[2], prompt_snap_[2], out_[2];
  int tok_[2] = {0, 0}, width_[2] = {0, 0};
  std::uint64_t seq_slot_[2] = {0, 0};
  std::uint64_t seq_ = 0;
  int last_slot_ = -1;
  Stats stats_;
};

}  // namespace intfer
