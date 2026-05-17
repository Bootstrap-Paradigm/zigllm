#import <Metal/Metal.h>

// Sync GPU: commit empty command buffer and wait
void metal_sync_gpu(void* queue_ptr) {
    if (!queue_ptr) return;
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    [cmd commit];
    [cmd waitUntilCompleted];
}

// Timed dispatch: start batch, encode, commit, wait, return microseconds
double metal_timed_dispatch(void* queue_ptr) {
    if (!queue_ptr) return -1;
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    [cmd commit];
    [cmd waitUntilCompleted];
    
    // GPU start/end time (nanoseconds)
    CFTimeInterval gpu_start = cmd.GPUStartTime;
    CFTimeInterval gpu_end = cmd.GPUEndTime;
    if (gpu_start == 0 || gpu_end == 0) return -1;
    return (gpu_end - gpu_start) * 1e6; // microseconds
}
