// JACCL-Fast v3 — Zero-Allocation Spin-Then-Park Multi-Wire ThreadPool
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace jaccl {

inline void cpu_pause() noexcept {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  asm volatile("pause" ::: "memory");
#endif
}

class ThreadPool {
 public:
  explicit ThreadPool(size_t threads) : stop_(false) {
    start_threads(threads);
  }

  ~ThreadPool() {
    stop_and_wait();
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Zero-allocation parallel dispatch for 0..n_wires-1 (first n_wires-1 on
  // workers, last wire inline on caller thread).
  template <typename Fn>
  void run_parallel(int n_wires, Fn&& fn) {
    if (n_wires <= 1 || workers_.empty()) {
      for (int w = 0; w < n_wires; ++w) {
        fn(w);
      }
      return;
    }

    const int n_bg = std::min<int>(n_wires - 1, static_cast<int>(workers_.size()));
    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mtx;

    // Install lightweight non-owning trampoline
    using FnRef = std::remove_reference_t<Fn>;
    struct Context {
      FnRef* fn;
      std::exception_ptr* exc;
      std::mutex* exc_mtx;
    } ctx{&fn, &first_exc, &exc_mtx};

    auto invoke = [](void* raw, int idx) {
      auto* c = static_cast<Context*>(raw);
      try {
        (*(c->fn))(idx);
      } catch (...) {
        std::lock_guard<std::mutex> lk(*(c->exc_mtx));
        if (!*(c->exc)) *(c->exc) = std::current_exception();
      }
    };

    current_ctx_ = &ctx;
    current_fn_ = invoke;
    active_bg_.store(n_bg, std::memory_order_relaxed);
    remaining_.store(n_bg, std::memory_order_relaxed);

    // Publish generation (release) so spinning workers wake in <0.5 us
    const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
    gen_.store(next_gen, std::memory_order_release);
    if (parked_.load(std::memory_order_acquire) > 0) {
      std::lock_guard<std::mutex> lk(mtx_);
      cv_.notify_all();
    }

    // Run remaining wires (normally just n_wires - 1) inline
    try {
      for (int w = n_bg; w < n_wires; ++w) {
        fn(w);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(exc_mtx);
      if (!first_exc) first_exc = std::current_exception();
    }

    // Spin-wait for background workers to complete
    while (remaining_.load(std::memory_order_acquire) > 0) {
      cpu_pause();
    }

    if (first_exc) {
      std::rethrow_exception(first_exc);
    }
  }

  void resize(size_t threads) {
    if (workers_.size() == threads) return;
    stop_and_wait();
    start_threads(threads);
  }

 private:
  void stop_and_wait() {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_.store(true, std::memory_order_release);
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
    stop_.store(false, std::memory_order_relaxed);
  }

  void start_threads(size_t n) {
    for (size_t i = 0; i < n; ++i) {
      workers_.emplace_back([this, idx = static_cast<int>(i)]() {
        uint64_t seen = gen_.load(std::memory_order_acquire);
        for (;;) {
          // Short spin window (~40 us) for sub-microsecond back-to-back collectives
          uint64_t cur = seen;
          for (int spin = 0; spin < 2000; ++spin) {
            cur = gen_.load(std::memory_order_acquire);
            if (cur != seen) break;
            cpu_pause();
          }
          if (cur == seen) {
            std::unique_lock<std::mutex> lk(mtx_);
            parked_.fetch_add(1, std::memory_order_release);
            cv_.wait(lk, [&]() {
              return stop_.load(std::memory_order_acquire) ||
                     gen_.load(std::memory_order_acquire) != seen;
            });
            parked_.fetch_sub(1, std::memory_order_release);
            cur = gen_.load(std::memory_order_acquire);
          }
          if (stop_.load(std::memory_order_acquire)) return;
          seen = cur;
          if (idx < active_bg_.load(std::memory_order_relaxed)) {
            current_fn_(current_ctx_, idx);
            remaining_.fetch_sub(1, std::memory_order_release);
          }
        }
      });
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mtx_;
  std::condition_variable cv_;
  alignas(128) std::atomic<uint64_t> gen_{0};
  alignas(128) std::atomic<int> remaining_{0};
  std::atomic<int> active_bg_{0};
  std::atomic<int> parked_{0};
  std::atomic<bool> stop_{false};
  void* current_ctx_{nullptr};
  void (*current_fn_)(void*, int){nullptr};
};

template <typename Fn>
inline void dispatch_wires(ThreadPool* pool, int n_wires, Fn&& fn) {
  if (n_wires <= 1 || pool == nullptr) {
    for (int lw = 0; lw < n_wires; lw++) {
      fn(lw);
    }
    return;
  }
  pool->run_parallel(n_wires, std::forward<Fn>(fn));
}

} // namespace jaccl
