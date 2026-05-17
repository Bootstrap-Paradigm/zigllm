// metal_zc.m — Zero-copy shim that wraps existing CPU memory as MTLBuffer
// without duplicating bytes. Complements metal_device_probe.m with a
// page-aligned-pointer acceptance path.
//
// Use-case: ggml_backend_buffer_get_base returns a CPU-addressable pointer
// into ggml's unified-memory pool on Apple Silicon. Wrapping that same
// address as an MTLBuffer lets MFA kernels dispatch directly against ggml's
// tensors — zero GPU↔CPU copies on the hot path.
//
// Prefix `metal_zc_` to keep identifiers distinct from metal_device_probe.m
// (allows both shims in the same exe without linker duplicates).

#import <Metal/Metal.h>
#import <unistd.h>

// Wrap an existing shared-memory pointer as an MTLBuffer without copying.
// Returns retained pointer (caller releases via metal_zc_release), or NULL
// if the pointer is not page-aligned. Apple's newBufferWithBytesNoCopy
// requires page alignment; if not aligned Metal silently copies into a
// new store which defeats the purpose.
void* metal_zc_wrap_pool(void* device, void* base_ptr, uint64_t size) {
    id<MTLDevice> d = (__bridge id<MTLDevice>)device;
    const size_t page = getpagesize();
    if (((uintptr_t)base_ptr % page) != 0) return NULL;
    if (size == 0) return NULL;
    id<MTLBuffer> b = [d newBufferWithBytesNoCopy:base_ptr
                                           length:size
                                          options:MTLResourceStorageModeShared
                                      deallocator:nil];
    if (b == nil) return NULL;
    return (__bridge_retained void*)b;
}

// Release a wrapped buffer (decrement its retain count).
void metal_zc_release(void* buf) {
    if (buf == NULL) return;
    id x = (__bridge_transfer id)buf;
    (void)x;
}

// Wait for all enqueued work on a queue. Same semantics as
// metal_device_probe.m's metal_wait_for_all but with zc_ prefix so this
// shim is fully standalone.
void metal_zc_wait(void* queue) {
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb commit];
    [cb waitUntilCompleted];
}

// Allocate a new private per-tensor MTLBuffer (shared storage so CPU can
// prime it e.g. with identity scale/bias).
void* metal_zc_new_buffer(void* device, uint64_t size) {
    id<MTLDevice> d = (__bridge id<MTLDevice>)device;
    id<MTLBuffer> b = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
    return (__bridge_retained void*)b;
}

// Fill `n` u16 slots starting at byte offset `offset` with `value`.
// Used to identity-init scale buffers and zero saved_stat scratch.
int metal_zc_fill_u16(void* buffer, uint64_t offset, uint32_t n, uint16_t value) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    uint16_t *dst = (uint16_t*)((uint8_t*)[b contents] + offset);
    if (dst == NULL) return -1;
    for (uint32_t i = 0; i < n; i++) dst[i] = value;
    return 0;
}
