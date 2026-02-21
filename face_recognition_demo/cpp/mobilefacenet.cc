#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "mobilefacenet.h"
#include "common.h"

int init_mobilefacenet_model(const char* model_path, mobilefacenet_context_t* ctx) {
    int ret;
    memset(ctx, 0, sizeof(mobilefacenet_context_t));

    ret = rknn_init(&ctx->rknn_ctx, (char*)model_path, 0, 0, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        rknn_destroy(ctx->rknn_ctx);
        return -1;
    }
    ctx->io_num = io_num;

    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query input fail! ret=%d\n", ret);
            return -1;
        }
    }

    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query output fail! ret=%d\n", ret);
            return -1;
        }
    }

    input_attrs[0].type = RKNN_TENSOR_UINT8;
    input_attrs[0].fmt = RKNN_TENSOR_NHWC;

    ctx->input_mems[0] = rknn_create_mem(ctx->rknn_ctx, input_attrs[0].size_with_stride);
    ret = rknn_set_io_mem(ctx->rknn_ctx, ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) {
        printf("input rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    for (uint32_t i = 0; i < io_num.n_output; i++) {
        ctx->output_mems[i] = rknn_create_mem(ctx->rknn_ctx, output_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx->rknn_ctx, ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) {
            printf("output rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }

    ctx->input_attrs = (rknn_tensor_attr*)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    ctx->output_attrs = (rknn_tensor_attr*)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    ctx->model_height = input_attrs[0].dims[1];
    ctx->model_width = input_attrs[0].dims[2];
    ctx->model_channel = input_attrs[0].dims[3];

    printf("MobileFaceNet model loaded: %dx%d, output feature size: %d\n", 
           ctx->model_width, ctx->model_height, FEATURE_SIZE);
    return 0;
}

int release_mobilefacenet_model(mobilefacenet_context_t* ctx) {
    if (ctx->rknn_ctx) {
        for (int i = 0; i < ctx->io_num.n_input; i++) {
            if (ctx->input_mems[i]) {
                rknn_destroy_mem(ctx->rknn_ctx, ctx->input_mems[i]);
            }
        }
        for (int i = 0; i < ctx->io_num.n_output; i++) {
            if (ctx->output_mems[i]) {
                rknn_destroy_mem(ctx->rknn_ctx, ctx->output_mems[i]);
            }
        }
        rknn_destroy(ctx->rknn_ctx);
        ctx->rknn_ctx = 0;
    }
    if (ctx->input_attrs) {
        free(ctx->input_attrs);
        ctx->input_attrs = NULL;
    }
    if (ctx->output_attrs) {
        free(ctx->output_attrs);
        ctx->output_attrs = NULL;
    }
    return 0;
}

int inference_mobilefacenet_model(mobilefacenet_context_t* ctx, float* feature) {
    int ret = rknn_run(ctx->rknn_ctx, NULL);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    float* output_data = (float*)ctx->output_mems[0]->virt_addr;
    memcpy(feature, output_data, FEATURE_SIZE * sizeof(float));

    float sum = 0;
    for (int i = 0; i < FEATURE_SIZE; i++) {
        sum += feature[i] * feature[i];
    }
    float norm = sqrtf(sum);
    if (norm > 1e-6f) {
        for (int i = 0; i < FEATURE_SIZE; i++) {
            feature[i] /= norm;
        }
    }

    return 0;
}
