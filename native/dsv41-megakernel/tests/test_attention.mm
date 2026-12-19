#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dsv41_config.hpp"
#include <cassert>
#include <cstdio>
#include <random>

using namespace dsv41;

int main(int argc, char** argv) {
  @autoreleasepool {
    assert(argc == 3);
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
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
          options.mathMode = MTLMathModeFast;
          options.languageVersion = MTLLanguageVersion3_2;
        }
        libs[version] = [dev newLibraryWithSource:src options:options error:&err];
        if (!libs[version]) { NSLog(@"%@", err); abort(); }
      }
      auto p = [dev newComputePipelineStateWithFunction:[libs[version] newFunctionWithName:name]
                                                 error:&err];
      if (!p) { NSLog(@"%@", err); abort(); }
      return p;
    };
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
    constexpr unsigned S = 3, H = 2, D = 512, K = 512, splits = 4;
    const unsigned sp[8] = {splits, 256, 2048, 128, K};
    KernelRunArgs args{};
    args.num_rows = S;
    args.local_heads = H;
    args.head_dim = D;
    args.rope_dim = 64;
    args.attn_scale = 1.f / sqrtf(D);
    args.index_topk = K;
    auto q = floats(S*H*D), kv = floats(256*D), compressed = floats(2048*D);
    auto sink = floats(H), freq = floats(32);
    for (bool split : {false, true}) {
      NSString* name = split ? @"dsv41_sparse_mla_2kv_splitk" : @"dsv41_sparse_mla_swa_fused_f16";
      id<MTLComputePipelineState> pipes[] = {pipeline(0, name), pipeline(1, name)};
      args.flags = split ? 16 : 0;
      for (unsigned ratio : {1, 2}) {
        args.compress_ratio = ratio;
        for (unsigned start : {0, 3, 125, 127, 254, 510, 511, 1022, 1023, 2045}) {
          id<MTLBuffer> out[2], ml[2];
          for (unsigned v = 0; v < 2; ++v) {
            BatchRowMeta meta[S]{};
            unsigned indices[S*K];
            for (unsigned i = 0; i < S; ++i) {
              meta[i].seq_pos = start+i;
              meta[i].csa_len = start+i+1;
              meta[i].swa_len = std::min(128u,start+i+1);
              unsigned valid = meta[i].csa_len / ratio;
              // Poison the bypassed identity table and use reverse order for indexed rows.
              for (unsigned j = 0; j < K; ++j)
                indices[i*K+j] = valid > K ? valid-1-j : (!v && j < valid ? j : ~0u);
            }
            auto idx = [dev newBufferWithBytes:indices length:sizeof indices options:MTLResourceStorageModeShared];
            out[v] = alloc(S*H*D*(split ? splits*4 : 2));
            ml[v] = alloc(S*H*splits*8);
            memset(out[v].contents, v, out[v].length);
            memset(ml[v].contents, v, ml[v].length);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipes[v]];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:kv offset:0 atIndex:1];
            [enc setBuffer:(split ? compressed : sink) offset:0 atIndex:2];
            [enc setBuffer:(split ? idx : freq) offset:0 atIndex:3];
            [enc setBytes:meta length:sizeof meta atIndex:4];
            [enc setBuffer:out[v] offset:0 atIndex:5];
            if (split) [enc setBuffer:ml[v] offset:0 atIndex:6];
            [enc setBytes:sp length:sizeof sp atIndex:6+split];
            [enc setBytes:&args length:sizeof args atIndex:7+split];
            [enc dispatchThreadgroups:MTLSizeMake(S*H, split ? splits : 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status == MTLCommandBufferStatusCompleted);
          }
          assert(!memcmp(out[0].contents, out[1].contents, out[0].length));
          if (split) assert(!memcmp(ml[0].contents, ml[1].contents, ml[0].length));
        }
      }
    }
    id<MTLComputePipelineState> draft[] = {pipeline(0, @"dsv41_dspark_block_attn"),
                                           pipeline(1, @"dsv41_dspark_block_attn")};
    auto block = floats(4*D), query = floats(4*H*D);
    const unsigned slot = 0, batch = 1, ring = 128;
    for (unsigned prefix : {0, 1, 127, 128, 129, 256, 4092}) {
      for (unsigned width : {2, 3, 4}) {
        id<MTLBuffer> out[2];
        for (unsigned v = 0; v < 2; ++v) {
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          out[v] = alloc(width*H*D*sizeof(float));
          memset(out[v].contents, v, out[v].length);
          [enc setComputePipelineState:draft[v]];
          [enc setBuffer:query offset:0 atIndex:0];
          [enc setBuffer:kv offset:0 atIndex:1];
          [enc setBuffer:block offset:0 atIndex:2];
          [enc setBuffer:sink offset:0 atIndex:3];
          [enc setBuffer:freq offset:0 atIndex:4];
          [enc setBytes:&slot length:sizeof slot atIndex:5];
          [enc setBytes:&prefix length:sizeof prefix atIndex:6];
          [enc setBuffer:out[v] offset:0 atIndex:7];
          [enc setBytes:&batch length:sizeof batch atIndex:8];
          [enc setBytes:&width length:sizeof width atIndex:9];
          [enc setBytes:&ring length:sizeof ring atIndex:10];
          [enc setBytes:&args length:sizeof args atIndex:11];
          [enc dispatchThreadgroups:MTLSizeMake(width*H,1,1)
              threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          assert(cmd.status == MTLCommandBufferStatusCompleted);
        }
        assert(!memcmp(out[0].contents, out[1].contents, out[0].length));
      }
    }
    puts("61 bitwise comparisons passed (20 sliding, 20 split-K, 21 draft)");
  }
}
