#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "retinaface.h"
#include "common.h"
#include "rknn_box_priors.h"

#define RETINAFACE_CONF_THRESH 0.5f
#define RETINAFACE_NMS_THRESH 0.2f
#define MAX_DETECTIONS 100

static const float VARIANCES[2] = {0.1f, 0.2f};

static float iou(float* box1, float* box2) {
    float x1 = fmax(box1[0], box2[0]);
    float y1 = fmax(box1[1], box2[1]);
    float x2 = fmin(box1[2], box2[2]);
    float y2 = fmin(box1[3], box2[3]);
    
    float inter = fmax(0, x2 - x1) * fmax(0, y2 - y1);
    float area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    float area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
    float union_area = area1 + area2 - inter;
    
    return inter / (union_area + 1e-6f);
}

static void nms(retinaface_result_t* results, int* count, float thresh) {
    int num = *count;
    int* keep = (int*)malloc(num * sizeof(int));
    for (int i = 0; i < num; i++) keep[i] = 1;
    
    for (int i = 0; i < num; i++) {
        if (!keep[i]) continue;
        for (int j = i + 1; j < num; j++) {
            if (!keep[j]) continue;
            float box1[4] = {results[i].x1, results[i].y1, results[i].x2, results[i].y2};
            float box2[4] = {results[j].x1, results[j].y1, results[j].x2, results[j].y2};
            if (iou(box1, box2) > thresh) {
                if (results[i].score > results[j].score) {
                    keep[j] = 0;
                } else {
                    keep[i] = 0;
                    break;
                }
            }
        }
    }
    
    int idx = 0;
    for (int i = 0; i < num; i++) {
        if (keep[i] && idx != i) {
            results[idx] = results[i];
            idx++;
        }
    }
    *count = idx;
    
    free(keep);
}

int init_retinaface_model(const char* model_path, retinaface_context_t* ctx) {
    int ret;
    memset(ctx, 0, sizeof(retinaface_context_t));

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

    printf("Creating input memory, size=%d\n", input_attrs[0].size_with_stride);
    
    ctx->input_mems[0] = rknn_create_mem(ctx->rknn_ctx, input_attrs[0].size_with_stride);
    if (ctx->input_mems[0] == NULL || ctx->input_mems[0]->virt_addr == NULL) {
        printf("rknn_create_mem for input failed!\n");
        return -1;
    }
    printf("Input memory created, virt_addr=%p\n", ctx->input_mems[0]->virt_addr);
    
    ret = rknn_set_io_mem(ctx->rknn_ctx, ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) {
        printf("input rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }

    for (uint32_t i = 0; i < io_num.n_output; i++) {
        printf("Creating output memory[%d], size=%d\n", i, output_attrs[i].size_with_stride);
        ctx->output_mems[i] = rknn_create_mem(ctx->rknn_ctx, output_attrs[i].size_with_stride);
        if (ctx->output_mems[i] == NULL || ctx->output_mems[i]->virt_addr == NULL) {
            printf("rknn_create_mem for output[%d] failed!\n", i);
            return -1;
        }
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

    printf("RetinaFace model loaded: %dx%d\n", ctx->model_width, ctx->model_height);
    return 0;
}

int release_retinaface_model(retinaface_context_t* ctx) {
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

int inference_retinaface_model(retinaface_context_t* ctx, retinaface_result_list_t* results) {
    results->count = 0;
    
    int ret = rknn_run(ctx->rknn_ctx, NULL);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    int8_t* bbox_i8 = (int8_t*)ctx->output_mems[0]->virt_addr;
    int8_t* score_i8 = (int8_t*)ctx->output_mems[1]->virt_addr;
    int8_t* landmark_i8 = (int8_t*)ctx->output_mems[2]->virt_addr;

    int bbox_zp = ctx->output_attrs[0].zp;
    float bbox_scale = ctx->output_attrs[0].scale;
    int score_zp = ctx->output_attrs[1].zp;
    float score_scale = ctx->output_attrs[1].scale;
    int landmark_zp = ctx->output_attrs[2].zp;
    float landmark_scale = ctx->output_attrs[2].scale;

    printf("[DEBUG] Output attrs:\n");
    printf("  bbox:   zp=%d scale=%.6f type=%d\n", bbox_zp, bbox_scale, ctx->output_attrs[0].type);
    printf("  score:  zp=%d scale=%.6f type=%d\n", score_zp, score_scale, ctx->output_attrs[1].type);
    printf("  landmark: zp=%d scale=%.6f type=%d\n", landmark_zp, landmark_scale, ctx->output_attrs[2].type);

    auto deqnt = [](int8_t qnt, int zp, float scale) -> float {
        return ((float)qnt - (float)zp) * scale;
    };

    int num_priors = 16800;
    const float (*prior_ptr)[4] = BOX_PRIORS_640;
    
    retinaface_result_t temp_results[MAX_DETECTIONS];
    int det_count = 0;

    for (int i = 0; i < num_priors && det_count < MAX_DETECTIONS; i++) {
        float face_score = deqnt(score_i8[i * 2 + 1], score_zp, score_scale);
        
        if (face_score > RETINAFACE_CONF_THRESH) {
            float prior_cx = prior_ptr[i][0];
            float prior_cy = prior_ptr[i][1];
            float prior_w = prior_ptr[i][2];
            float prior_h = prior_ptr[i][3];
            
            float box_x = deqnt(bbox_i8[i * 4 + 0], bbox_zp, bbox_scale) * VARIANCES[0] * prior_w + prior_cx;
            float box_y = deqnt(bbox_i8[i * 4 + 1], bbox_zp, bbox_scale) * VARIANCES[0] * prior_h + prior_cy;
            float box_w = expf(deqnt(bbox_i8[i * 4 + 2], bbox_zp, bbox_scale) * VARIANCES[1]) * prior_w;
            float box_h = expf(deqnt(bbox_i8[i * 4 + 3], bbox_zp, bbox_scale) * VARIANCES[1]) * prior_h;
            
            float xmin = (box_x - box_w * 0.5f) * ctx->model_width;
            float ymin = (box_y - box_h * 0.5f) * ctx->model_height;
            float xmax = (box_x + box_w * 0.5f) * ctx->model_width;
            float ymax = (box_y + box_h * 0.5f) * ctx->model_height;
            
            if (det_count < 3) {
                printf("[DEBUG] Face %d: score=%.3f box=(%.1f,%.1f,%.1f,%.1f)\n", 
                       det_count, face_score, xmin, ymin, xmax, ymax);
            }
            
            temp_results[det_count].x1 = xmin;
            temp_results[det_count].y1 = ymin;
            temp_results[det_count].x2 = xmax;
            temp_results[det_count].y2 = ymax;
            temp_results[det_count].score = face_score;
            
            for (int j = 0; j < 5; j++) {
                temp_results[det_count].landmarks[j * 2] = 
                    deqnt(landmark_i8[i * 10 + j * 2], landmark_zp, landmark_scale) * VARIANCES[0] * prior_w + prior_cx;
                temp_results[det_count].landmarks[j * 2 + 1] = 
                    deqnt(landmark_i8[i * 10 + j * 2 + 1], landmark_zp, landmark_scale) * VARIANCES[0] * prior_h + prior_cy;
            }
            
            det_count++;
        }
    }

    nms(temp_results, &det_count, RETINAFACE_NMS_THRESH);

    if (det_count > 16) det_count = 16;
    results->count = det_count;
    for (int i = 0; i < det_count; i++) {
        results->results[i] = temp_results[i];
    }

    return 0;
}
