#ifndef RETINAFACE_H
#define RETINAFACE_H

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

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
#if defined(RV1106_1103)
    rknn_tensor_mem* input_mems[1];
    rknn_tensor_mem* output_mems[4];
    rknn_dma_buf img_dma_buf;
#endif
    int model_channel;
    int model_width;
    int model_height;
    bool is_quant;
} retinaface_context_t;

typedef struct {
    float x1, y1, x2, y2;
    float score;
    float landmarks[10];
} retinaface_result_t;

typedef struct {
    int count;
    retinaface_result_t results[16];
} retinaface_result_list_t;

int init_retinaface_model(const char* model_path, retinaface_context_t* ctx);
int release_retinaface_model(retinaface_context_t* ctx);
int inference_retinaface_model(retinaface_context_t* ctx, retinaface_result_list_t* results);

#endif
