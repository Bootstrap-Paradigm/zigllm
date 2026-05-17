// metal_bridge.m — Bridge between MLX-C arrays and MFA Metal buffers
//
// On Apple Silicon, MLX arrays and MFA buffers share the same unified memory.
// This shim creates MTLBuffer wrappers around raw pointers (zero-copy).

#import <Metal/Metal.h>
#import <stdint.h>

// Global device (set once from ggml's Metal device)
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

void metal_bridge_init(void* device, void* queue) {
    g_device = (__bridge id<MTLDevice>)device;
    g_queue = (__bridge id<MTLCommandQueue>)queue;
}

// Create MTLBuffer wrapping existing memory (zero-copy on Apple Silicon)
void* metal_bridge_wrap_buffer(const void* ptr, uint64_t size) {
    if (!g_device || !ptr) return NULL;

    // pageAlignedLength rounds up to page boundary
    id<MTLBuffer> buf = [g_device newBufferWithBytesNoCopy:(void*)ptr
                                                    length:(NSUInteger)size
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
    if (!buf) {
        // Fallback: allocate + copy (still fast on unified memory)
        buf = [g_device newBufferWithBytes:ptr
                                    length:(NSUInteger)size
                                   options:MTLResourceStorageModeShared];
    }
    return (__bridge_retained void*)buf;
}

// Release a wrapped buffer
void metal_bridge_release_buffer(void* buffer) {
    if (buffer) {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buffer;
        buf = nil; // ARC releases
    }
}

// Create command buffer and wait for completion (for accurate timing)
void metal_bridge_sync(void) {
    if (!g_queue) return;
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    [cmd commit];
    [cmd waitUntilCompleted];
}

// Get raw pointer from MTLBuffer (for verification)
const void* metal_bridge_buffer_contents(void* buffer) {
    if (!buffer) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return buf.contents;
}
