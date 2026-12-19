#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dsv41_config.hpp"
#include <cassert>
#include <cstdio>
#include <random>

using namespace dsv41;

// Compare a previous full-row shader with the compact shader on identical inputs.
// Run from the native directory. See README for the build and baseline commands.
int main(int argc, char** argv) {
  @autoreleasepool {
    assert(argc == 3);
    const auto last = slot_logit_mask(0, 40, false, true);
    const auto mixed = slot_logit_mask(0, 1, true, false) |
                       slot_logit_mask(1, 12, false, true) |
                       slot_logit_mask(13, 27, false, false);
    assert(last == (1ull << 39) && mixed == 4097);
    assert(slot_logit_mask(0, 40, false, false) == 0);
    assert(slot_logit_mask(3, 5, true, false) == 248);
    assert(LogitRows(40, 0).count == 0);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    printf("%s\n", dev.name.UTF8String);
    auto pipeline = [&](int version, NSString* name) {
      static id<MTLLibrary> libs[2];
      NSError* err = nil;
      if (!libs[version]) {
        auto src = [NSString stringWithContentsOfFile:@(argv[1 + version])
                                           encoding:NSUTF8StringEncoding error:&err];
        assert(src);
        libs[version] = [dev newLibraryWithSource:src options:nil error:&err];
        if (!libs[version]) { NSLog(@"%@", err); abort(); }
      }
      auto p = [dev newComputePipelineStateWithFunction:[libs[version] newFunctionWithName:name]
                                                 error:&err];
      if (!p) { NSLog(@"%@", err); abort(); }
      return p;
    };
    id<MTLComputePipelineState> norm[2], logits[2], stage[2], reduce[2];
    for (int i = 0; i < 2; ++i) {
      norm[i] = pipeline(i, @"dsv41_final_collapse_rms_norm");
      logits[i] = pipeline(i, @"dsv41_lm_head_logits_local");
      stage[i] = pipeline(i, @"dsv41_lm_head_vocab_tiled_stage1");
      reduce[i] = pipeline(i, @"dsv41_lm_head_vocab_reduce_stage2");
    }
    constexpr uint32_t H = 5120, V = 21547;
    auto alloc = [&](size_t n) {
      return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    };
    std::mt19937 rng(42);
    auto floats = [&](size_t n) {
      auto b = alloc(n * 4);
      for (size_t i = 0; i < n; ++i)
        static_cast<float*>(b.contents)[i] = float(int(rng() % 2049) - 1024) / 1024;
      return b;
    };
    // An odd starting position must keep the previous chunk's even row.
    // A full 40-row chunk writes 20 more pairs before the gather runs.
    {
      constexpr uint32_t D = 512;
      auto save = pipeline(1, @"dsv41_comp_save_pending");
      auto gather = pipeline(1, @"dsv41_comp_gather_pairs");
      auto kv = floats(40*D), gate = floats(40*D);
      auto pk = floats(2*kPendingPairs*D), pg = floats(2*kPendingPairs*D);
      auto pair = alloc(2*D*4), gates = alloc(2*D*4);
      auto meta = alloc(40*sizeof(BatchRowMeta));
      auto m = static_cast<BatchRowMeta*>(meta.contents);
      KernelRunArgs a{};
      a.num_rows = 40;
      a.head_dim = D;
      for (uint32_t start : {1u, 63u, 129u}) {
        const uint32_t prior = kPendingPairs + ((start >> 1) & (kPendingPairs-1));
        float expected[2][D];
        memcpy(expected[0], static_cast<float*>(pk.contents) + prior*D, D*4);
        memcpy(expected[1], static_cast<float*>(pg.contents) + prior*D, D*4);
        for (uint32_t i = 0; i < 40; ++i) {
          m[i].slot_id = 1;
          m[i].seq_pos = start + i;
        }
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:save];
        [e setBuffer:kv offset:0 atIndex:0];
        [e setBuffer:gate offset:0 atIndex:1];
        [e setBuffer:meta offset:0 atIndex:2];
        [e setBuffer:pk offset:0 atIndex:3];
        [e setBuffer:pg offset:0 atIndex:4];
        [e setBytes:&a length:sizeof(a) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(40,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        uint32_t desc[8] = {1, start/2, 2, UINT32_MAX, 0};
        uint32_t count = 1;
        [e setComputePipelineState:gather];
        [e setBuffer:pk offset:0 atIndex:2];
        [e setBuffer:pg offset:0 atIndex:3];
        [e setBytes:desc length:sizeof(desc) atIndex:4];
        [e setBuffer:pair offset:0 atIndex:5];
        [e setBuffer:gates offset:0 atIndex:6];
        [e setBytes:&count length:4 atIndex:7];
        [e setBytes:&a length:sizeof(a) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        assert(!memcmp(pair.contents, expected[0], D*4));
        assert(!memcmp(gates.contents, expected[1], D*4));
        assert(!memcmp(static_cast<float*>(pair.contents)+D, kv.contents, D*4));
        assert(!memcmp(static_cast<float*>(gates.contents)+D, gate.contents, D*4));
        for (uint32_t i = 1; i < 40; i += 2) {
          const uint32_t r = kPendingPairs + (((start+i) >> 1) & (kPendingPairs-1));
          assert(!memcmp(static_cast<float*>(pk.contents)+r*D, static_cast<float*>(kv.contents)+i*D, D*4));
          assert(!memcmp(static_cast<float*>(pg.contents)+r*D, static_cast<float*>(gate.contents)+i*D, D*4));
        }
      }
      puts("Pending KV and gate rows survived full prefill across ring boundaries");
    }
    // Compare the stable order of dedup entries and all BF16 outputs. Using
    // precomputed random activations isolates routing from the upstream GEMM.
    {
      struct Entry { uint32_t expert, hits; uint8_t row[40]; float weight[40]; };
      constexpr uint32_t E = 48, I = 384, M = 512;
      auto bytes = [&](size_t n, uint8_t mask, uint8_t base) {
        auto buf = alloc(n);
        for (size_t i = 0; i < n; ++i)
          static_cast<uint8_t*>(buf.contents)[i] = base + (rng() & mask);
        return buf;
      };
      auto eq = bytes(E*M*I/2, 255, 0), es = bytes(E*M*I/32, 7, 119);
      auto sq = bytes(M*I, 255, 0), ss = bytes(M*I/32, 7, 119);
      auto act = floats(48*40*I), shared = floats(10*I);
      auto bias = alloc(E*4), up = alloc(12), routes = alloc(12);
      auto scores = alloc(E*10*4);
      id<MTLBuffer> entries[2], unique[2], out[2];
      id<MTLComputePipelineState> router[2], down[2];
      for (int i = 0; i < 2; ++i) {
        entries[i] = alloc(48*sizeof(Entry));
        unique[i] = alloc(4);
        out[i] = alloc(10*M*2);
        router[i] = pipeline(i, @"dsv41_moe_router_topk_dedup");
        down[i] = pipeline(i, @"dsv41_moe_down_fused_slice_to_bf16");
      }
      auto dispatch_down = [&](int i, KernelRunArgs a, size_t row, bool serial_math) {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:router[i]];
        [enc setBuffer:scores offset:row*E*4 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:entries[i] offset:row*a.top_k*sizeof(Entry) atIndex:2];
        [enc setBuffer:unique[i] offset:0 atIndex:3];
        [enc setBuffer:up offset:0 atIndex:4];
        [enc setBuffer:routes offset:0 atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(a.num_rows == 1 ? 32u : 256u,1,1)];
        [enc setComputePipelineState:down[i]];
        [enc setBuffer:act offset:row*a.top_k*40*I*4 atIndex:0];
        [enc setBuffer:entries[i] offset:row*a.top_k*sizeof(Entry) atIndex:1];
        [enc setBuffer:unique[i] offset:0 atIndex:2];
        [enc setBuffer:eq offset:0 atIndex:3];
        [enc setBuffer:es offset:0 atIndex:4];
        [enc setBuffer:shared offset:row*I*4 atIndex:5];
        [enc setBuffer:sq offset:0 atIndex:6];
        [enc setBuffer:ss offset:0 atIndex:7];
        [enc setBuffer:out[i] offset:row*a.slice_count*2 atIndex:8];
        [enc setBytes:&a length:sizeof(a) atIndex:9];
        if (serial_math) {
          [enc dispatchThreadgroups:MTLSizeMake(a.slice_count/32,a.num_rows,1)
              threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(M/8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
      };
      for (uint32_t k : {3u, 6u}) for (uint32_t n = 2; n*k <= 32; ++n) {
        for (int sample = 0; sample < 5; ++sample) @autoreleasepool {
          auto sc = static_cast<float*>(scores.contents);
          for (uint32_t j = 0; j < n*E; ++j)
            sc[j] = sample == 0 ? 1.f : float(1 + rng()%128) / 128;
          KernelRunArgs a{};
          a.num_rows = n;
          a.n_routed_experts = E;
          a.top_k = k;
          a.routed_scale = 1.5f;
          a.norm_topk_prob = 1;
          a.hidden_size = M;
          a.local_inter_size = I;
          a.slice_start = sample%2 ? 0 : M/2;
          a.slice_count = M/2;
          for (int i = 0; i < 2; ++i) dispatch_down(i, a, 0, false);
          assert(!memcmp(unique[0].contents, unique[1].contents, 4));
          uint32_t count = *static_cast<uint32_t*>(unique[0].contents);
          assert(count >= k && count <= n*k);
          for (uint32_t j = 0; j < count; ++j) {
            auto& x = static_cast<Entry*>(entries[0].contents)[j];
            auto& y = static_cast<Entry*>(entries[1].contents)[j];
            assert(x.expert == y.expert && x.hits == y.hits && x.hits <= n);
            assert(!memcmp(x.row, y.row, x.hits));
            assert(!memcmp(x.weight, y.weight, x.hits * 4));
          }
          assert(!memcmp(out[0].contents, out[1].contents, n*a.slice_count*2));
        }
      }
      // Compare one verification dispatch with n independent serial
      // dispatches on identical rows. Include shared experts and ties.
      for (int i = 0; i < 2; ++i)
        down[i] = pipeline(i, @"dsv41_moe_down_fused_s1_to_bf16");
      for (uint32_t n = 2; n <= 8; ++n) {
        for (int sample = 0; sample < 5; ++sample) @autoreleasepool {
          auto sc = static_cast<float*>(scores.contents);
          for (uint32_t j = 0; j < n*E; ++j)
            sc[j] = sample == 0 ? 1.f : float(1 + rng()%128) / 128;
          KernelRunArgs a{};
          a.num_rows = 1;
          a.n_routed_experts = E;
          a.top_k = 6;
          a.routed_scale = 1.5f;
          a.norm_topk_prob = 1;
          a.hidden_size = a.slice_count = M;
          a.local_inter_size = I;
          for (uint32_t r = 0; r < n; ++r) dispatch_down(0, a, r, true);
          a.num_rows = n;
          a.flags = kRowLocalExperts;
          dispatch_down(1, a, 0, true);
          assert(*static_cast<uint32_t*>(unique[1].contents) == n*a.top_k);
          for (uint32_t j = 0; j < n*a.top_k; ++j) {
            auto& x = static_cast<Entry*>(entries[0].contents)[j];
            auto& y = static_cast<Entry*>(entries[1].contents)[j];
            assert(x.expert == y.expert && y.hits == 1 && y.row[0] == j/a.top_k);
            assert(x.weight[0] == y.weight[0]);
          }
          assert(!memcmp(out[0].contents, out[1].contents, n*M*2));
        }
      }
      puts("Row-local verification matched serial routing and BF16 results");
      puts("MoE routing and BF16 down projection matched");
    }
    auto streams = floats(40 * 4 * H), pre = floats(40 * 4), scale = floats(H);
    auto weights = alloc(V * H * 2), hidden = alloc(40 * H * 4), partials = alloc(40 * 128 * 16);
    for (size_t i = 0; i < V * H; ++i)
      static_cast<uint16_t*>(weights.contents)[i] = 0x3b00 | (rng() & 0x80ff);
    id<MTLBuffer> output[2] = {alloc(40 * V * 4), alloc(40 * V * 4)};
    struct Case { uint32_t n; uint64_t mask; };
    for (auto c : {Case{1, 1}, Case{5, 31}, Case{40, last}, Case{40, mixed}, Case{40, ~0ull}}) {
      for (bool greedy : {false, true}) {
        LogitRows rows(c.n, c.mask);
        std::vector<double> times[2];
        for (int trial = 0; trial < 24; ++trial) {
          for (int j = 0; j < 2; ++j) @autoreleasepool {
            int i = j ^ (trial & 1);
            KernelRunArgs a{};
            a.num_rows = i ? rows.count : c.n;
            a.hidden_size = H;
            a.hc_mult = 4;
            a.rms_norm_eps = kRmsNormEps;
            a.vocab_local = V;
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            auto dispatch = [&](int groups, int threads) {
              [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            [e setComputePipelineState:norm[i]];
            [e setBuffer:streams offset:0 atIndex:0];
            [e setBuffer:pre offset:0 atIndex:1];
            [e setBuffer:scale offset:0 atIndex:2];
            [e setBuffer:hidden offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            if (i) [e setBytes:rows.ids length:rows.count * 4 atIndex:5];
            dispatch(a.num_rows, 256);
            [e setBuffer:hidden offset:0 atIndex:0];
            [e setBuffer:weights offset:0 atIndex:1];
            if (greedy) {
              [e setComputePipelineState:stage[i]];
              [e setBuffer:partials offset:0 atIndex:3];
              dispatch(128, 128);
              [e setComputePipelineState:reduce[i]];
              [e setBuffer:partials offset:0 atIndex:0];
              [e setBuffer:output[i] offset:0 atIndex:1];
              [e setBytes:&a length:sizeof(a) atIndex:2];
              dispatch(a.num_rows, 128);
            } else {
              [e setComputePipelineState:logits[i]];
              [e setBuffer:output[i] offset:0 atIndex:2];
              [e setBytes:&a length:sizeof(a) atIndex:3];
              dispatch((V + 3) / 4, 128);
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            if (trial >= 3) times[i].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
          }
          const size_t bytes = greedy ? 16 : V * 4;
          for (unsigned k = 0; k < rows.count; ++k) {
            auto old = static_cast<char*>(output[0].contents) + rows.ids[k] * bytes;
            auto now = static_cast<char*>(output[1].contents) + k * bytes;
            assert(!memcmp(old, now, bytes));
          }
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        printf("%s %u -> %u rows, identical, median %.3f -> %.3f ms\n",
               greedy ? "greedy" : "logits", c.n, rows.count, times[0][10], times[1][10]);
      }
    }
  }
}
