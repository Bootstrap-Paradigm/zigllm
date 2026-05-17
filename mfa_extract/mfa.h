// Minimal C header for MFA ops - extracted from ccv/lib/nnc/mfa/
// BSD-3-Clause (liuliu/ccv)
// Only the ops needed for diffusion inference

#ifndef MFA_H
#define MFA_H

#include <stdint.h>
#include <stddef.h>

#define CCV_NNC_MAX_DIM_ALLOC (12)

// Opaque types (C side)
typedef void ccv_nnc_mfa_context_t;
typedef void mtl_buffer_t;
typedef void mtl_command_queue_t;
typedef void mtl_device_t;

typedef struct {
    void* command_buffer;
    void* command_encoder;
    uint16_t batched_command_count;
    uint8_t command_active;
} mtl_command_batch_t;

// Context
ccv_nnc_mfa_context_t* ccv_nnc_init_mfa_context(mtl_device_t* device);
void ccv_nnc_deinit_mfa_context(ccv_nnc_mfa_context_t* context);
uint8_t ccv_nnc_mfa_context_supported(ccv_nnc_mfa_context_t* context);
mtl_buffer_t* ccv_nnc_mfa_request_scratch(ccv_nnc_mfa_context_t* context, const uint64_t size);

// Command batch
mtl_command_batch_t* ccv_nnc_start_command_batch(mtl_command_queue_t* command_queue);
void ccv_nnc_finish_command_batch(mtl_command_batch_t* command_batch);

// === GEMM ===
typedef struct {
    uint64_t data_type;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint8_t A_trans;
    uint8_t B_trans;
    uint8_t D_trans;
    uint8_t fused_bias;
    uint8_t register_float;
    uint8_t use_neural_accelerators;
    uint32_t batch_dimension;
    uint32_t batch_stride_a;
    uint32_t batch_stride_b;
    uint32_t batch_stride_c;
    uint32_t batch_stride_d;
} ccv_nnc_mfa_gemm_params_t;

void ccv_nnc_mfa_prepare_gemm(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gemm_params_t params);
void ccv_nnc_mfa_encode_gemm(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gemm_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Attention (FlashAttention) ===
typedef struct {
    uint8_t Q_trans;
    uint8_t K_trans;
    uint8_t V_trans;
    uint8_t O_trans;
    uint8_t batched;
    uint8_t masked;
    uint8_t upcast;
    uint8_t type;
    uint8_t use_neural_accelerators;
    uint8_t use_quantized_attention;
    uint32_t R;
    uint32_t C;
    uint32_t Hq;
    uint32_t Hk;
    uint32_t D;
    float alpha;
    uint64_t data_type;
    uint32_t batch_dims_q[CCV_NNC_MAX_DIM_ALLOC];
    uint32_t batch_dims_mask[CCV_NNC_MAX_DIM_ALLOC];
} ccv_nnc_mfa_attention_params_t;

void ccv_nnc_mfa_prepare_attention(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_attention_params_t params);
void ccv_nnc_mfa_encode_attention(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_attention_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Normalization (group_norm / layer_norm / rms_norm) ===
typedef struct {
    uint64_t data_type;
    uint32_t channel_count;
    uint32_t channel_groups;
    uint32_t sequence_count;
    float epsilon;
    uint8_t elementwise_affine;
    uint8_t scale_translation_batched;
    uint8_t normalization_type;
    uint8_t reuse_saved_statistics;
    uint32_t batch_dims_data[CCV_NNC_MAX_DIM_ALLOC];
    uint32_t batch_dims_scale_translation[CCV_NNC_MAX_DIM_ALLOC];
    uint32_t src_batch_stride;
    uint32_t dst_batch_stride;
} ccv_nnc_mfa_normalization_params_t;

void ccv_nnc_mfa_prepare_normalization(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_normalization_params_t params);
void ccv_nnc_mfa_encode_normalization(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_normalization_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Conv3D (video convolution) ===
typedef struct {
    uint64_t data_type;
    uint32_t batch_size;
    uint32_t input_channels;
    uint32_t output_channels;
    uint32_t groups;
    uint32_t input_dimensions[3];
    uint32_t output_dimensions[3];
    uint32_t filter_dimensions[3];
    uint32_t stride_dimensions[3];
    uint32_t dilation_dimensions[3];
    uint32_t padding_left;
    uint32_t padding_right;
    uint32_t padding_top;
    uint32_t padding_bottom;
    uint8_t format;
    uint8_t fused_bias;
    uint8_t use_neural_accelerators;
} ccv_nnc_mfa_conv3d_params_t;

void ccv_nnc_mfa_prepare_conv3d(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_conv3d_params_t params);
void ccv_nnc_mfa_encode_conv3d(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_conv3d_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === GELU ===
typedef struct {
    uint8_t gradient;
    uint8_t tanh;
    uint64_t data_type;
    uint32_t length;
} ccv_nnc_mfa_gelu_params_t;

void ccv_nnc_mfa_prepare_gelu(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gelu_params_t params);
void ccv_nnc_mfa_encode_gelu(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gelu_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Swish (SiLU) ===
typedef struct {
    uint8_t gradient;
    float beta;
    uint64_t data_type;
    uint32_t length;
} ccv_nnc_mfa_swish_params_t;

void ccv_nnc_mfa_prepare_swish(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_swish_params_t params);
void ccv_nnc_mfa_encode_swish(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_swish_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Add (residual) ===
typedef struct {
    uint64_t data_type;
    uint8_t args;
    uint32_t length;
} ccv_nnc_mfa_add_params_t;

void ccv_nnc_mfa_prepare_add(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_add_params_t params);
void ccv_nnc_mfa_encode_add(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_add_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Sigmoid ===
typedef struct {
    uint8_t gradient;
    uint64_t data_type;
    uint32_t length;
} ccv_nnc_mfa_sigmoid_params_t;

void ccv_nnc_mfa_prepare_sigmoid(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_sigmoid_params_t params);
void ccv_nnc_mfa_encode_sigmoid(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_sigmoid_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Cast (dtype conversion) ===
typedef struct {
    uint64_t original_data_type;
    uint64_t data_type;
    uint32_t length;
} ccv_nnc_mfa_cast_params_t;

void ccv_nnc_mfa_prepare_cast(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_cast_params_t params);
void ccv_nnc_mfa_encode_cast(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_cast_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

// === Depalettize (quantized weight loading) ===
typedef struct {
    uint64_t data_type;
    uint32_t length;
    uint8_t qbits;
    uint32_t number_in_group;
} ccv_nnc_mfa_depalettize_params_t;

void ccv_nnc_mfa_prepare_depalettize(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_depalettize_params_t params);
void ccv_nnc_mfa_encode_depalettize(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_depalettize_params_t params,
    mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#endif // MFA_H
