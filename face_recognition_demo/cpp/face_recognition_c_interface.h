#ifndef FACE_RECOGNITION_C_INTERFACE_H
#define FACE_RECOGNITION_C_INTERFACE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[64];
    float feature[128];
    int feature_size;
} face_info_t;

typedef struct {
    int x1, y1, x2, y2;
    float score;
    float landmarks[10];
} face_detect_result_t;

int face_recognition_init(const char* retinaface_model_path, 
                          const char* mobilefacenet_model_path);

void face_recognition_deinit(void);

int start_face_enrollment(void);

void stop_face_enrollment(void);

void face_enrollment_get_frame(uint8_t* buffer);

int face_enrollment_get_detection(face_detect_result_t* result);

int face_enrollment_save(const char* name);

int face_recognize(char* name_out, int name_out_size, float* similarity_out);

int face_database_save(const char* db_path);

int face_database_load(const char* db_path);

int face_database_get_count(void);

int face_database_get_face(int index, face_info_t* info);

int face_database_delete_face(const char* name);

void face_database_clear(void);

#ifdef __cplusplus
}
#endif

#endif
