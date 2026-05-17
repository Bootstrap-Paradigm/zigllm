// metal_device_probe.m — Minimal ObjC helpers to acquire MTLDevice + Queue
// from Zig, bypassing the Claude-Code-bash-nil bug of MTLCreateSystemDefaultDevice
// (per memory reference_metal_sandbox_gotcha.md). Uses MTLCopyAllDevices.

#import <Metal/Metal.h>

void* metal_copy_default_device(void) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    if (devs.count == 0) return NULL;
    id<MTLDevice> d = devs[0];
    return (__bridge_retained void*)d;
}

void* metal_new_command_queue(void* device) {
    id<MTLDevice> d = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = [d newCommandQueue];
    return (__bridge_retained void*)q;
}

void metal_release(void* o) {
    if (o == NULL) return;
    id x = (__bridge_transfer id)o;
    (void)x;
}

// Wait for all enqueued work on queue to complete.
void metal_wait_for_all(void* queue) {
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb commit];
    [cb waitUntilCompleted];
}

// Read the first float16 (as uint16_t bits) from an MTLBuffer. Returns 0 if
// buffer has no shared storage (CPU cannot access).
uint16_t metal_buffer_read_first_u16(void* buffer) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    uint16_t *ptr = (uint16_t*)[b contents];
    if (ptr == NULL) return 0;
    return *ptr;
}

// Write N u16 values to buffer contents. Returns 0 on success, -1 if buffer
// has no CPU-accessible storage.
int metal_buffer_write_u16(void* buffer, const uint16_t* src, uint32_t n) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    uint16_t *dst = (uint16_t*)[b contents];
    if (dst == NULL) return -1;
    memcpy(dst, src, n * sizeof(uint16_t));
    return 0;
}

// Zero the first n u16 of buffer contents. Returns 0 on success, -1 if no CPU access.
int metal_buffer_zero_u16(void* buffer, uint32_t n) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    uint16_t *dst = (uint16_t*)[b contents];
    if (dst == NULL) return -1;
    memset(dst, 0, n * sizeof(uint16_t));
    return 0;
}

// Read N u16 values from buffer. Returns 0 on success, -1 if no CPU access.
int metal_buffer_read_u16(void* buffer, uint16_t* dst, uint32_t n) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    const uint16_t *src = (const uint16_t*)[b contents];
    if (src == NULL) return -1;
    memcpy(dst, src, n * sizeof(uint16_t));
    return 0;
}

// Allocate a new MTLBuffer of `size` bytes with CPU-shared storage.
// Returns retained pointer; caller releases via metal_release.
// NOTE: ccv_nnc_mfa_request_scratch returns a SINGLE shared buffer — never use
// it for per-tensor allocations; use this instead.
void* metal_new_buffer_shared(void* device, uint64_t size) {
    id<MTLDevice> d = (__bridge id<MTLDevice>)device;
    id<MTLBuffer> b = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
    return (__bridge_retained void*)b;
}
