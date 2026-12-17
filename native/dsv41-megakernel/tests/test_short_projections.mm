#include "dsv41_config.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace dsv41;

int main(int argc, char **argv) {
  @autoreleasepool {
    assert(argc == 3 || argc == 4);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    assert(dev);
    auto queue = [dev newCommandQueue];
    printf("%s\n", dev.name.UTF8String);
    auto pipeline = [&](int version, NSString *name) {
      static id<MTLLibrary> libs[2];
      NSError *err = nil;
      if (!libs[version]) {
        auto src = [NSString stringWithContentsOfFile:@(argv[1 + version])
                                             encoding:NSUTF8StringEncoding
                                                error:&err];
        assert(src);
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = MTLLanguageVersion3_2;
        libs[version] = [dev newLibraryWithSource:src options:opts error:&err];
        if (!libs[version]) {
          NSLog(@"%@", err);
          abort();
        }
      }
      auto p = [dev newComputePipelineStateWithFunction:[libs[version] newFunctionWithName:name]
                                                  error:&err];
      if (!p) {
        NSLog(@"%@", err);
        abort();
      }
      return p;
    };
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    struct Shape {
      const char *name;
      unsigned K, M;
      bool bf16, expert;
    };
    for (auto [name, K, M, bf16, expert] :
         {Shape{"qa", 5120, 1280, false, false}, Shape{"kv", 5120, 512, false, false},
          Shape{"qb11", 1280, 5632, false, false}, Shape{"qb10", 1280, 5120, false, false},
          Shape{"ob2", 2048, 5120, true, false}, Shape{"ob3", 3072, 5120, true, false},
          Shape{"shared", 5120, 384, false, true}})
      @autoreleasepool {
        id<MTLComputePipelineState> pipe[2];
        for (int i = 0; i < 2; i++)
          pipe[i] = pipeline(i, expert ? @"dsv41_moe_shared_mxfp8_gate_up_2d" : @"dsv41_mxfp8_gemm_f16x");
        unsigned seed = argc == 4 ? atoi(argv[3]) : 999;
        std::mt19937 rng(seed + M + K);
        auto q3 = alloc(M * K), s3 = alloc(M * K / 32);
        auto x = alloc(K * 40 * 2), q = alloc(M * K), s = alloc(M * K / 32), dummy = alloc(4);
        id<MTLBuffer> out[2] = {alloc(M * 40 * 4), alloc(M * 40 * 4)};
        for (unsigned j = 0; j < K * 40; j++)
          static_cast<_Float16 *>(x.contents)[j] = float(int(rng() % 2000001) - 1000000) / 1000000;
        for (unsigned j = 0; j < M * K; j++)
          static_cast<uint8_t *>(q.contents)[j] = rng() % 256;
        for (unsigned j = 0; j < M * K / 32; j++)
          static_cast<uint8_t *>(s.contents)[j] = 109 + rng() % 16;
        for (unsigned j = 0; j < M * K; j++)
          static_cast<uint8_t *>(q3.contents)[j] = rng() % 256;
        for (unsigned j = 0; j < M * K / 32; j++)
          static_cast<uint8_t *>(s3.contents)[j] = 109 + rng() % 16;
        // Time the short rows and check the full supported range for bitwise parity.
        for (unsigned n = 1; n <= 40; n++) {
          unsigned rounds = n <= 3 ? 15 : 1;
          unsigned reps = n <= 3 ? 16 : 1;
          memset(out[0].contents, 0x55, out[0].length);
          memset(out[1].contents, 0xaa, out[1].length);
          KernelRunArgs a{};
          a.num_rows = n;
          a.local_inter_size = M;
          a.hidden_size = K;
          a.swiglu_limit = kSwigluLimit;
          unsigned dims[8] = {n, M, K, M, 0, unsigned(bf16)};
          double times[2][15];
          for (int r = 0; r < rounds; r++)
            for (int i : {r % 2, 1 - r % 2})
              @autoreleasepool {
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pipe[i]];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:q offset:0 atIndex:1];
                [enc setBuffer:s offset:0 atIndex:2];
                if (expert) {
                  [enc setBuffer:q3 offset:0 atIndex:3];
                  [enc setBuffer:s3 offset:0 atIndex:4];
                  [enc setBuffer:out[i] offset:0 atIndex:5];
                  [enc setBytes:&a length:sizeof(a) atIndex:6];
                } else {
                  [enc setBuffer:(bf16 ? dummy : out[i]) offset:0 atIndex:3];
                  [enc setBuffer:(bf16 ? out[i] : dummy) offset:0 atIndex:4];
                  [enc setBytes:dims length:sizeof dims atIndex:5];
                }
                for (int run = 0; run < reps; run++)
                  [enc dispatchThreadgroups:MTLSizeMake(M / 2, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status == MTLCommandBufferStatusCompleted);
                times[i][r] = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / reps;
              }
          size_t bytes = M * n * (bf16 ? 2 : 4);
          if (memcmp(out[0].contents, out[1].contents, bytes)) {
            fprintf(stderr, "Mismatch seed %u %s rows %u\n", seed, name, n);
            return 1;
          }
          for (auto &row : times)
            std::sort(row, row + rounds);
          printf("%u %s %u %.3f %.3f %zu\n", seed, name, n, times[0][rounds / 2], times[1][rounds / 2],
                 bytes);
        }
      }
  }
}
