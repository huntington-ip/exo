#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Exhaust every four-nibble combination and every E4M3 byte in every lane.
// Check raw half bits, including negative zero and the model's NaN-to-zero rule.
static uint16_t expected(unsigned code, bool fp8) {
  constexpr float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  const unsigned sign = fp8 ? 128 : 8;
  const unsigned mag = code & (sign - 1);
  if (fp8 && mag == 127) return 0;
  float value;
  if (!fp8) value = fp4[mag];
  else if (mag < 8) value = mag / 512.0f;
  else value = std::ldexp(1.0f + (mag & 7) / 8.0f, int(mag >> 3) - 7);
  return std::bit_cast<uint16_t>(static_cast<_Float16>((code & sign) ? -value : value));
}

int main(int argc, char** argv) {
  @autoreleasepool {
    assert(argc == 2);
    auto device = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    auto src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    assert(src);
    src = [src stringByAppendingString:
      @"\nkernel void check_weight_decode(device ushort4* out [[buffer(0)]],"
       "uint i [[thread_position_in_grid]]) {"
       "  out[2*i] = as_type<ushort4>(fp4_to_half4(i));"
       "  out[2*i+1] = as_type<ushort4>(fp8_to_half4(i | ((65535u-i)<<16)));"
       "}\n"];
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
      options.mathMode = MTLMathModeFast;
      options.languageVersion = MTLLanguageVersion3_2;
    }
    auto lib = [device newLibraryWithSource:src options:options error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    auto fn = [lib newFunctionWithName:@"check_weight_decode"];
    auto pipe = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pipe) { NSLog(@"%@", err); return 1; }
    auto output = [device newBufferWithLength:65536*16 options:MTLResourceStorageModeShared];
    auto queue = [device newCommandQueue];
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:output offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    assert(cmd.status == MTLCommandBufferStatusCompleted);
    auto bits = static_cast<const uint16_t*>(output.contents);
    for (unsigned i = 0; i < 65536; ++i) {
      unsigned packed = i | ((65535u-i) << 16);
      for (unsigned lane = 0; lane < 4; ++lane) {
        assert(bits[8*i+lane] == expected((i >> (4*lane)) & 15, false));
        assert(bits[8*i+4+lane] == expected((packed >> (8*lane)) & 255, true));
      }
    }
    printf("%s passed 524288 bitwise FP4 and FP8 checks\n", device.name.UTF8String);
  }
}
