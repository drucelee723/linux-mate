#ifndef MOBILEFACENET_H
#define MOBILEFACENET_H

#include "rknn_api.h"
#include "common.h"

#ifndef RKNN_DMA_BUF_DEFINED
#define RKNN_DMA_BUF_DEFINED
#if defined(RV1106_1103)
typedef struct {
    char *dma_buf_virt_addr;
    int dma_buf_fd;
    int size;
} rknn_dma_buf;
#endif
#endif

#define FEATURE_SIZE 128

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
#if defined(RV1106_1103)
    rknn_tensor_mem* input_mems[1];
    rknn_tensor_mem* output_mems[1];
    rknn_dma_buf img_dma_buf;
#endif
    int model_channel;
    int model_width;
    int model_height;
    bool is_quant;
} mobilefacenet_context_t;

int init_mobilefacenet_model(const char* model_path, mobilefacenet_context_t* ctx);
int release_mobilefacenet_model(mobilefacenet_context_t* ctx);
int inference_mobilefacenet_model(mobilefacenet_context_t* ctx, float* feature);

#endif
