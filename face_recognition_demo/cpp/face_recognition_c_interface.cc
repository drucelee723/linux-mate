#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "face_recognition_c_interface.h"
#include "retinaface.h"

#define DISP_WIDTH 320
#define DISP_HEIGHT 240
#define DISP_OUT_WIDTH 200
#define DISP_OUT_HEIGHT 120
#define PIXEL_SIZE 2
#define DB_MAX_FACES 50
#define DB_FILE_PATH "./face_database.bin"
#define FACE_IMG_SIZE 64

static retinaface_context_t retinaface_ctx;
static bool retinaface_initialized = false;

static pthread_t camera_thread;
static bool camera_running = false;
static pthread_mutex_t camera_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool camera_stop = false;

static uint8_t* frame_buffer = NULL;
static face_detect_result_t current_detection;
static bool has_detection = false;
static cv::Mat current_face_crop;

static face_info_t face_database[DB_MAX_FACES];
static uint8_t face_images[DB_MAX_FACES][FACE_IMG_SIZE * FACE_IMG_SIZE];
static int face_count = 0;
static pthread_mutex_t db_mutex = PTHREAD_MUTEX_INITIALIZER;

static void* _camera_loop(void* arg);

int face_recognition_init(const char* retinaface_model_path, 
                          const char* mobilefacenet_model_path) {
    (void)mobilefacenet_model_path;
    
    if (retinaface_initialized) {
        return 0;
    }

    frame_buffer = (uint8_t*)malloc(DISP_OUT_WIDTH * DISP_OUT_HEIGHT * PIXEL_SIZE);
    if (!frame_buffer) {
        printf("Failed to allocate frame buffer\n");
        return -1;
    }

    if (init_retinaface_model(retinaface_model_path, &retinaface_ctx) != 0) {
        printf("Failed to init RetinaFace model\n");
        free(frame_buffer);
        return -1;
    }
    retinaface_initialized = true;

    face_database_load(DB_FILE_PATH);

    return 0;
}

void face_recognition_deinit(void) {
    stop_face_enrollment();

    if (retinaface_initialized) {
        release_retinaface_model(&retinaface_ctx);
        retinaface_initialized = false;
    }

    if (frame_buffer) {
        free(frame_buffer);
        frame_buffer = NULL;
    }

    face_database_save(DB_FILE_PATH);
}

static void* _camera_loop(void* arg) {
    (void)arg;
    printf("[DEBUG] _camera_loop start\n");
    fflush(stdout);
    
    int disp_width = DISP_WIDTH;
    int disp_height = DISP_HEIGHT;
    int model_width = retinaface_ctx.model_width;
    int model_height = retinaface_ctx.model_height;
    
    cv::Mat bgr(disp_height, disp_width, CV_8UC3);
    cv::Mat disp_out(DISP_OUT_HEIGHT, DISP_OUT_WIDTH, CV_16UC1);
    cv::Mat model_input(model_height, model_width, CV_8UC3, retinaface_ctx.input_mems[0]->virt_addr);

    cv::VideoCapture cap;
    cap.set(cv::CAP_PROP_FRAME_WIDTH, disp_width * 2);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, disp_height * 2);
    cap.open(0);

    if (!cap.isOpened()) {
        printf("[ERROR] Camera open failed\n");
        fflush(stdout);
        camera_running = false;
        return NULL;
    }

    printf("[DEBUG] Camera opened, starting loop\n");
    fflush(stdout);

    int frame_count = 0;
    while (!camera_stop) {
        cap >> bgr;
        if (bgr.empty()) continue;
        
        if (bgr.cols != disp_width || bgr.rows != disp_height) {
            cv::resize(bgr, bgr, cv::Size(disp_width, disp_height), 0, 0, cv::INTER_LINEAR);
        }
        
        cv::resize(bgr, model_input, cv::Size(model_width, model_height), 0, 0, cv::INTER_LINEAR);

        retinaface_result_list_t results;
        inference_retinaface_model(&retinaface_ctx, &results);

        frame_count++;
        if (frame_count % 30 == 0) {
            printf("[DEBUG] frame %d, inference count=%d\n", frame_count, results.count);
            fflush(stdout);
        }

        pthread_mutex_lock(&camera_mutex);
        
        cv::Mat draw_bgr = bgr.clone();
        
        if (results.count > 0) {
            has_detection = true;
            int x1 = (int)(results.results[0].x1 * disp_width / model_width);
            int y1 = (int)(results.results[0].y1 * disp_height / model_height);
            int x2 = (int)(results.results[0].x2 * disp_width / model_width);
            int y2 = (int)(results.results[0].y2 * disp_height / model_height);
            
            current_detection.x1 = x1;
            current_detection.y1 = y1;
            current_detection.x2 = x2;
            current_detection.y2 = y2;
            current_detection.score = results.results[0].score;
            
            x1 = std::max(0, x1);
            y1 = std::max(0, y1);
            x2 = std::min(disp_width - 1, x2);
            y2 = std::min(disp_height - 1, y2);
            
            if (x2 > x1 && y2 > y1) {
                current_face_crop = bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
            }

            cv::rectangle(draw_bgr, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
        } else {
            has_detection = false;
        }

        cv::resize(draw_bgr, draw_bgr, cv::Size(DISP_OUT_WIDTH, DISP_OUT_HEIGHT), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(draw_bgr, disp_out, cv::COLOR_BGR2BGR565);
        if (frame_buffer) {
            memcpy(frame_buffer, disp_out.data, DISP_OUT_WIDTH * DISP_OUT_HEIGHT * PIXEL_SIZE);
        }
        
        pthread_mutex_unlock(&camera_mutex);
    }

    printf("[DEBUG] Camera loop exiting, releasing camera...\n");
    fflush(stdout);
    cap.release();
    printf("[DEBUG] Camera released, thread exiting\n");
    fflush(stdout);
    
    return NULL;
}

int start_face_enrollment(void) {
    pthread_mutex_lock(&camera_mutex);
    if (camera_running) {
        pthread_mutex_unlock(&camera_mutex);
        return -1;
    }
    camera_running = true;
    camera_stop = false;
    pthread_mutex_unlock(&camera_mutex);

    if (pthread_create(&camera_thread, NULL, _camera_loop, NULL) != 0) {
        camera_running = false;
        return -1;
    }

    return 0;
}

void stop_face_enrollment(void) {
    pthread_mutex_lock(&camera_mutex);
    if (!camera_running) {
        pthread_mutex_unlock(&camera_mutex);
        return;
    }
    camera_stop = true;
    pthread_mutex_unlock(&camera_mutex);

    pthread_join(camera_thread, NULL);
    camera_running = false;
}

void face_enrollment_get_frame(uint8_t* buffer) {
    pthread_mutex_lock(&camera_mutex);
    if (frame_buffer) {
        memcpy(buffer, frame_buffer, DISP_OUT_WIDTH * DISP_OUT_HEIGHT * PIXEL_SIZE);
    }
    pthread_mutex_unlock(&camera_mutex);
}

int face_enrollment_get_detection(face_detect_result_t* result) {
    pthread_mutex_lock(&camera_mutex);
    if (has_detection && result) {
        memcpy(result, &current_detection, sizeof(face_detect_result_t));
        pthread_mutex_unlock(&camera_mutex);
        return 1;
    }
    pthread_mutex_unlock(&camera_mutex);
    return -1;
}

static void compute_face_hash(const cv::Mat& face, uint8_t* hash_out) {
    cv::Mat gray, resized;
    cv::cvtColor(face, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, resized, cv::Size(FACE_IMG_SIZE, FACE_IMG_SIZE));
    memcpy(hash_out, resized.data, FACE_IMG_SIZE * FACE_IMG_SIZE);
}

static float compare_faces(const uint8_t* hash1, const uint8_t* hash2) {
    int match = 0;
    int total = FACE_IMG_SIZE * FACE_IMG_SIZE;
    
    for (int i = 0; i < total; i++) {
        int diff = abs((int)hash1[i] - (int)hash2[i]);
        if (diff < 30) {
            match++;
        }
    }
    
    return (float)match / total;
}

int face_enrollment_save(const char* name) {
    pthread_mutex_lock(&camera_mutex);
    if (!has_detection || current_face_crop.empty()) {
        pthread_mutex_unlock(&camera_mutex);
        printf("No face detected\n");
        return -1;
    }
    
    cv::Mat face_to_save = current_face_crop.clone();
    pthread_mutex_unlock(&camera_mutex);

    pthread_mutex_lock(&db_mutex);
    if (face_count >= DB_MAX_FACES) {
        printf("Face database is full\n");
        pthread_mutex_unlock(&db_mutex);
        return -1;
    }

    strncpy(face_database[face_count].name, name, 63);
    face_database[face_count].name[63] = '\0';
    face_database[face_count].feature_size = FACE_IMG_SIZE * FACE_IMG_SIZE;
    memset(face_database[face_count].feature, 0, sizeof(float) * 128);
    
    compute_face_hash(face_to_save, face_images[face_count]);
    face_count++;
    pthread_mutex_unlock(&db_mutex);

    printf("Face '%s' saved successfully\n", name);
    face_database_save(DB_FILE_PATH);

    return 0;
}

int face_recognize(char* name_out, int name_out_size, float* similarity_out) {
    pthread_mutex_lock(&camera_mutex);
    if (!has_detection || current_face_crop.empty()) {
        pthread_mutex_unlock(&camera_mutex);
        return -1;
    }
    
    cv::Mat face_to_check = current_face_crop.clone();
    pthread_mutex_unlock(&camera_mutex);

    pthread_mutex_lock(&db_mutex);
    if (face_count == 0) {
        pthread_mutex_unlock(&db_mutex);
        if (name_out && name_out_size > 0) {
            strncpy(name_out, "Unknown", name_out_size - 1);
            name_out[name_out_size - 1] = '\0';
        }
        if (similarity_out) *similarity_out = 0;
        return -2;
    }

    uint8_t query_hash[FACE_IMG_SIZE * FACE_IMG_SIZE];
    compute_face_hash(face_to_check, query_hash);

    float best_similarity = -1;
    int best_index = -1;

    for (int i = 0; i < face_count; i++) {
        float sim = compare_faces(query_hash, face_images[i]);
        if (sim > best_similarity) {
            best_similarity = sim;
            best_index = i;
        }
    }
    pthread_mutex_unlock(&db_mutex);

    const float SIMILARITY_THRESHOLD = 0.65f;
    
    if (best_index >= 0 && best_similarity > SIMILARITY_THRESHOLD) {
        if (name_out && name_out_size > 0) {
            pthread_mutex_lock(&db_mutex);
            strncpy(name_out, face_database[best_index].name, name_out_size - 1);
            name_out[name_out_size - 1] = '\0';
            pthread_mutex_unlock(&db_mutex);
        }
        if (similarity_out) *similarity_out = best_similarity;
        return 1;
    } else {
        if (name_out && name_out_size > 0) {
            strncpy(name_out, "Unknown", name_out_size - 1);
            name_out[name_out_size - 1] = '\0';
        }
        if (similarity_out) *similarity_out = best_similarity;
        return 0;
    }
}

int face_database_save(const char* db_path) {
    FILE* fp = fopen(db_path, "wb");
    if (!fp) {
        printf("Failed to open database file for writing\n");
        return -1;
    }

    pthread_mutex_lock(&db_mutex);
    fwrite(&face_count, sizeof(int), 1, fp);
    for (int i = 0; i < face_count; i++) {
        fwrite(&face_database[i], sizeof(face_info_t), 1, fp);
        fwrite(face_images[i], FACE_IMG_SIZE * FACE_IMG_SIZE, 1, fp);
    }
    pthread_mutex_unlock(&db_mutex);

    fclose(fp);
    return 0;
}

int face_database_load(const char* db_path) {
    FILE* fp = fopen(db_path, "rb");
    if (!fp) {
        printf("Database file not found, starting with empty database\n");
        return 0;
    }

    pthread_mutex_lock(&db_mutex);
    face_count = 0;
    
    int count;
    if (fread(&count, sizeof(int), 1, fp) != 1) {
        fclose(fp);
        pthread_mutex_unlock(&db_mutex);
        return -1;
    }

    if (count > DB_MAX_FACES) {
        count = DB_MAX_FACES;
    }

    for (int i = 0; i < count; i++) {
        if (fread(&face_database[i], sizeof(face_info_t), 1, fp) != 1) {
            break;
        }
        if (fread(face_images[i], FACE_IMG_SIZE * FACE_IMG_SIZE, 1, fp) != 1) {
            break;
        }
        face_count++;
    }
    pthread_mutex_unlock(&db_mutex);

    fclose(fp);
    printf("Loaded %d faces from database\n", face_count);
    return 0;
}

int face_database_get_count(void) {
    pthread_mutex_lock(&db_mutex);
    int count = face_count;
    pthread_mutex_unlock(&db_mutex);
    return count;
}

int face_database_get_face(int index, face_info_t* info) {
    pthread_mutex_lock(&db_mutex);
    if (index < 0 || index >= face_count) {
        pthread_mutex_unlock(&db_mutex);
        return -1;
    }
    memcpy(info, &face_database[index], sizeof(face_info_t));
    pthread_mutex_unlock(&db_mutex);
    return 0;
}

int face_database_delete_face(const char* name) {
    pthread_mutex_lock(&db_mutex);
    int found = -1;
    for (int i = 0; i < face_count; i++) {
        if (strcmp(face_database[i].name, name) == 0) {
            found = i;
            break;
        }
    }
    
    if (found >= 0) {
        for (int i = found; i < face_count - 1; i++) {
            memcpy(&face_database[i], &face_database[i + 1], sizeof(face_info_t));
            memcpy(face_images[i], face_images[i + 1], FACE_IMG_SIZE * FACE_IMG_SIZE);
        }
        face_count--;
        pthread_mutex_unlock(&db_mutex);
        face_database_save(DB_FILE_PATH);
        return 0;
    }
    
    pthread_mutex_unlock(&db_mutex);
    return -1;
}

void face_database_clear(void) {
    pthread_mutex_lock(&db_mutex);
    face_count = 0;
    pthread_mutex_unlock(&db_mutex);
    face_database_save(DB_FILE_PATH);
}
