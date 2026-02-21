#include "ui_FaceRegPage.h"
#if LV_USE_SIMULATOR == 0
#include "../../../face_recognition_demo/cpp/face_recognition_c_interface.h"
#endif

#define DISP_WIDTH 320
#define DISP_HEIGHT 240
#define NAME_MAX_LEN 16
#define MAX_FACES_DISPLAY 20

typedef enum {
    VIEW_RECOGNIZE,
    VIEW_ENROLL,
    VIEW_MANAGE
} view_mode_t;

static view_mode_t current_view = VIEW_RECOGNIZE;

static lv_obj_t* main_page;
static lv_obj_t* recognize_panel;
static lv_obj_t* enroll_panel;
static lv_obj_t* manage_panel;

static lv_obj_t* kb;
static lv_obj_t* name_textarea;
static lv_obj_t* cam_img;
static lv_obj_t* status_label;
static lv_obj_t* enroll_btn;

static lv_obj_t* recog_cam_img;
static lv_obj_t* recog_result_label;
static lv_obj_t* recog_status_label;

static lv_obj_t* face_list;
static lv_obj_t* list_count_label;
static lv_obj_t* delete_btn;
static lv_obj_t* selected_name_label;

static lv_obj_t* tab_btn_recog;
static lv_obj_t* tab_btn_enroll;
static lv_obj_t* tab_btn_manage;

static lv_timer_t* frame_timer;
static bool face_initialized = false;
static bool enrollment_active = false;
static bool face_detected = false;
static char current_name[NAME_MAX_LEN + 1] = {0};
static char selected_name[NAME_MAX_LEN + 1] = {0};

static lv_image_dsc_t img_dsc = {
    .header.w = 200,
    .header.h = 120,
    .data_size = 200 * 120 * 2,
    .header.cf = LV_COLOR_FORMAT_RGB565,
    .data = NULL,
};

static uint8_t* img_data_buf = NULL;

#if LV_USE_SIMULATOR == 1
static char sim_face_names[MAX_FACES_DISPLAY][NAME_MAX_LEN + 1];
static int sim_face_count = 0;
static int sim_recog_index = -1;
static lv_timer_t* sim_recog_timer = NULL;

static void sim_init_faces(void) {
    strcpy(sim_face_names[0], "Alice");
    strcpy(sim_face_names[1], "Bob");
    strcpy(sim_face_names[2], "Charlie");
    sim_face_count = 3;
}

static void sim_recog_timer_cb(lv_timer_t* timer) {
    static int counter = 0;
    counter++;
    if (counter % 30 == 0) {
        if (sim_face_count > 0) {
            sim_recog_index = (sim_recog_index + 1) % sim_face_count;
            lv_label_set_text_fmt(recog_result_label, 
                LV_SYMBOL_OK " Hello, %s!", sim_face_names[sim_recog_index]);
            lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0x00FF00), 0);
        } else {
            lv_label_set_text(recog_result_label, LV_SYMBOL_CLOSE " No registered faces");
            lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0xFF6600), 0);
        }
    }
}
#endif

static const char* keyboard_map[] = {
    "Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P", "\n",
    "A", "S", "D", "F", "G", "H", "J", "K", "L", "\n",
    "Z", "X", "C", "V", "B", "N", "M", LV_SYMBOL_BACKSPACE, "\n",
    " ", " ", LV_SYMBOL_OK, ""
};

static void switch_view(view_mode_t view);
static void refresh_face_list(void);
static void update_button_states(void);

static void ui_event_Gesture(lv_event_t* e) {
    lv_event_code_t code = lv_event_get_code(e);
    if (code == LV_EVENT_GESTURE) {
        lv_dir_t dir = lv_indev_get_gesture_dir(lv_indev_get_act());
        if (dir == LV_DIR_LEFT || dir == LV_DIR_RIGHT) {
            lv_lib_pm_OpenPrePage(&page_manager);
        }
    }
}

static void tab_btn_cb(lv_event_t* e) {
    lv_obj_t* btn = lv_event_get_target(e);
    if (btn == tab_btn_recog) {
        switch_view(VIEW_RECOGNIZE);
    } else if (btn == tab_btn_enroll) {
        switch_view(VIEW_ENROLL);
    } else {
        switch_view(VIEW_MANAGE);
    }
}

static void kb_event_cb(lv_event_t* e) {
    lv_event_code_t code = lv_event_get_code(e);
    lv_obj_t* obj = lv_event_get_target(e);
    
    if (code == LV_EVENT_VALUE_CHANGED) {
        uint16_t btn_id = lv_btnmatrix_get_selected_btn(obj);
        const char* txt = lv_btnmatrix_get_btn_text(obj, btn_id);
        
        if (txt == NULL) return;
        
        if (strcmp(txt, LV_SYMBOL_BACKSPACE) == 0) {
            int len = strlen(current_name);
            if (len > 0) {
                current_name[len - 1] = '\0';
                lv_textarea_set_text(name_textarea, current_name);
            }
        } else if (strcmp(txt, LV_SYMBOL_OK) == 0) {
            if (strlen(current_name) > 0) {
                lv_label_set_text(status_label, "Registering...");
#if LV_USE_SIMULATOR == 0
                if (enrollment_active && face_enrollment_save(current_name) == 0) {
                    lv_label_set_text(status_label, "Registered!");
                    memset(current_name, 0, sizeof(current_name));
                    lv_textarea_set_text(name_textarea, "");
                } else if (!enrollment_active) {
                    lv_label_set_text(status_label, "No face detected");
                } else {
                    lv_label_set_text(status_label, "Failed");
                }
#else
                if (sim_face_count < MAX_FACES_DISPLAY) {
                    strcpy(sim_face_names[sim_face_count], current_name);
                    sim_face_count++;
                    lv_label_set_text(status_label, "Registered!");
                } else {
                    lv_label_set_text(status_label, "Database full");
                }
                memset(current_name, 0, sizeof(current_name));
                lv_textarea_set_text(name_textarea, "");
                refresh_face_list();
#endif
            }
        } else if (strcmp(txt, " ") != 0) {
            int len = strlen(current_name);
            if (len < NAME_MAX_LEN) {
                current_name[len] = txt[0];
                current_name[len + 1] = '\0';
                lv_textarea_set_text(name_textarea, current_name);
            }
        }
        update_button_states();
    }
}

static void enroll_btn_cb(lv_event_t* e) {
    if (strlen(current_name) > 0) {
        lv_label_set_text(status_label, "Registering...");
#if LV_USE_SIMULATOR == 0
        if (face_detected && face_enrollment_save(current_name) == 0) {
            lv_label_set_text(status_label, "Registered!");
            memset(current_name, 0, sizeof(current_name));
            lv_textarea_set_text(name_textarea, "");
        } else if (!face_detected) {
            lv_label_set_text(status_label, "No face detected");
        } else {
            lv_label_set_text(status_label, "Failed");
        }
#else
        if (sim_face_count < MAX_FACES_DISPLAY) {
            strcpy(sim_face_names[sim_face_count], current_name);
            sim_face_count++;
            lv_label_set_text(status_label, "Registered!");
        } else {
            lv_label_set_text(status_label, "Database full");
        }
        memset(current_name, 0, sizeof(current_name));
        lv_textarea_set_text(name_textarea, "");
        refresh_face_list();
#endif
        update_button_states();
    }
}

static void list_btn_cb(lv_event_t* e) {
    lv_obj_t* btn = lv_event_get_target(e);
    const char* name = lv_list_get_button_text(face_list, btn);
    if (name) {
        strncpy(selected_name, name, NAME_MAX_LEN);
        selected_name[NAME_MAX_LEN] = '\0';
        lv_label_set_text_fmt(selected_name_label, "Selected: %s", selected_name);
        lv_obj_remove_state(delete_btn, LV_STATE_DISABLED);
    }
}

static void delete_btn_cb(lv_event_t* e) {
    if (strlen(selected_name) > 0) {
#if LV_USE_SIMULATOR == 0
        face_database_delete_face(selected_name);
#else
        int found = -1;
        for (int i = 0; i < sim_face_count; i++) {
            if (strcmp(sim_face_names[i], selected_name) == 0) {
                found = i;
                break;
            }
        }
        if (found >= 0) {
            for (int i = found; i < sim_face_count - 1; i++) {
                strcpy(sim_face_names[i], sim_face_names[i + 1]);
            }
            sim_face_count--;
        }
#endif
        selected_name[0] = '\0';
        lv_label_set_text(selected_name_label, "Select a face");
        lv_obj_add_state(delete_btn, LV_STATE_DISABLED);
        refresh_face_list();
    }
}

static int recog_counter = 0;

static void timer_frame_cb(lv_timer_t* timer) {
#if LV_USE_SIMULATOR == 0
    if (current_view == VIEW_RECOGNIZE) {
        if (img_dsc.data) {
            face_enrollment_get_frame((uint8_t*)img_dsc.data);
            lv_img_set_src(recog_cam_img, &img_dsc);
            
            face_detect_result_t result;
            if (face_enrollment_get_detection(&result) > 0) {
                lv_label_set_text(recog_status_label, "Face detected");
                
                recog_counter++;
                if (recog_counter >= 10) {
                    recog_counter = 0;
                    
                    char recog_name[64];
                    float similarity;
                    int ret = face_recognize(recog_name, sizeof(recog_name), &similarity);
                    
                    if (ret > 0) {
                        lv_label_set_text_fmt(recog_result_label, 
                            LV_SYMBOL_OK " Hello, %s!", recog_name);
                        lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0x00FF00), 0);
                    } else if (ret == 0) {
                        lv_label_set_text(recog_result_label, LV_SYMBOL_CLOSE " Unknown");
                        lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0xFF6600), 0);
                    } else if (ret == -2) {
                        lv_label_set_text(recog_result_label, LV_SYMBOL_WARNING " No faces registered");
                        lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0xFFFF00), 0);
                    }
                }
            } else {
                lv_label_set_text(recog_status_label, "No face");
                lv_label_set_text(recog_result_label, "Waiting for face...");
                lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0xAAAAAA), 0);
                recog_counter = 0;
            }
        }
    } else if (current_view == VIEW_ENROLL) {
        if (img_dsc.data) {
            face_enrollment_get_frame((uint8_t*)img_dsc.data);
            lv_img_set_src(cam_img, &img_dsc);
            
            face_detect_result_t result;
            face_detected = (face_enrollment_get_detection(&result) > 0);
            
            if (face_detected) {
                lv_label_set_text(status_label, "Face detected");
            } else {
                lv_label_set_text(status_label, "No face");
            }
            update_button_states();
        }
    }
#endif
}

static void update_button_states(void) {
    bool name_valid = strlen(current_name) > 0;
    
    if (name_valid && face_detected) {
        lv_obj_remove_state(enroll_btn, LV_STATE_DISABLED);
    } else {
        lv_obj_add_state(enroll_btn, LV_STATE_DISABLED);
    }
}

static void refresh_face_list(void) {
    lv_obj_clean(face_list);
    int count = 0;
    
#if LV_USE_SIMULATOR == 0
    count = face_database_get_count();
    face_info_t info;
    for (int i = 0; i < count && i < MAX_FACES_DISPLAY; i++) {
        if (face_database_get_face(i, &info) == 0) {
            lv_obj_t* btn = lv_list_add_button(face_list, LV_SYMBOL_IMAGE, info.name);
            lv_obj_add_event_cb(btn, list_btn_cb, LV_EVENT_CLICKED, NULL);
        }
    }
#else
    count = sim_face_count;
    for (int i = 0; i < count; i++) {
        lv_obj_t* btn = lv_list_add_button(face_list, LV_SYMBOL_IMAGE, sim_face_names[i]);
        lv_obj_add_event_cb(btn, list_btn_cb, LV_EVENT_CLICKED, NULL);
    }
#endif
    
    lv_label_set_text_fmt(list_count_label, "Total: %d faces", count);
}

static void switch_view(view_mode_t view) {
    current_view = view;
    
    lv_obj_add_flag(recognize_panel, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(enroll_panel, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(manage_panel, LV_OBJ_FLAG_HIDDEN);
    
    lv_obj_set_style_bg_color(tab_btn_recog, lv_palette_main(LV_PALETTE_GREY), 0);
    lv_obj_set_style_bg_color(tab_btn_enroll, lv_palette_main(LV_PALETTE_GREY), 0);
    lv_obj_set_style_bg_color(tab_btn_manage, lv_palette_main(LV_PALETTE_GREY), 0);
    
    if (view == VIEW_RECOGNIZE) {
        lv_obj_remove_flag(recognize_panel, LV_OBJ_FLAG_HIDDEN);
        lv_obj_set_style_bg_color(tab_btn_recog, lv_palette_main(LV_PALETTE_BLUE), 0);
#if LV_USE_SIMULATOR == 1
        if (sim_recog_timer == NULL) {
            sim_recog_timer = lv_timer_create(sim_recog_timer_cb, 100, NULL);
        }
        lv_timer_resume(sim_recog_timer);
#endif
    } else if (view == VIEW_ENROLL) {
#if LV_USE_SIMULATOR == 1
        if (sim_recog_timer) {
            lv_timer_pause(sim_recog_timer);
        }
#endif
        lv_obj_remove_flag(enroll_panel, LV_OBJ_FLAG_HIDDEN);
        lv_obj_set_style_bg_color(tab_btn_enroll, lv_palette_main(LV_PALETTE_BLUE), 0);
    } else {
#if LV_USE_SIMULATOR == 1
        if (sim_recog_timer) {
            lv_timer_pause(sim_recog_timer);
        }
#endif
        lv_obj_remove_flag(manage_panel, LV_OBJ_FLAG_HIDDEN);
        lv_obj_set_style_bg_color(tab_btn_manage, lv_palette_main(LV_PALETTE_BLUE), 0);
        refresh_face_list();
    }
}

void ui_FaceRegPage_init(void) {
    main_page = lv_obj_create(NULL);
    lv_obj_remove_flag(main_page, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_style_bg_color(main_page, lv_color_hex(0x1E1E1E), 0);
    
    img_data_buf = (uint8_t*)malloc(200 * 120 * 2);
    if (img_data_buf) {
        memset(img_data_buf, 0x18, 200 * 120 * 2);
        img_dsc.data = img_data_buf;
    }
    
#if LV_USE_SIMULATOR == 1
    sim_init_faces();
#endif
    
    lv_obj_t* tab_bar = lv_obj_create(main_page);
    lv_obj_set_size(tab_bar, 320, 30);
    lv_obj_set_pos(tab_bar, 0, 0);
    lv_obj_set_style_bg_color(tab_bar, lv_color_hex(0x2D2D2D), 0);
    lv_obj_set_style_pad_all(tab_bar, 2, 0);
    lv_obj_remove_flag(tab_bar, LV_OBJ_FLAG_SCROLLABLE);
    
    tab_btn_recog = lv_btn_create(tab_bar);
    lv_obj_set_size(tab_btn_recog, 102, 26);
    lv_obj_set_pos(tab_btn_recog, 2, 2);
    lv_obj_set_style_bg_color(tab_btn_recog, lv_palette_main(LV_PALETTE_BLUE), 0);
    lv_obj_add_event_cb(tab_btn_recog, tab_btn_cb, LV_EVENT_CLICKED, NULL);
    lv_obj_t* lbl0 = lv_label_create(tab_btn_recog);
    lv_label_set_text(lbl0, LV_SYMBOL_IMAGE " Recognize");
    lv_obj_set_style_text_color(lbl0, lv_color_white(), 0);
    lv_obj_set_style_text_font(lbl0, &lv_font_montserrat_12, 0);
    lv_obj_center(lbl0);
    
    tab_btn_enroll = lv_btn_create(tab_bar);
    lv_obj_set_size(tab_btn_enroll, 102, 26);
    lv_obj_set_pos(tab_btn_enroll, 107, 2);
    lv_obj_set_style_bg_color(tab_btn_enroll, lv_palette_main(LV_PALETTE_GREY), 0);
    lv_obj_add_event_cb(tab_btn_enroll, tab_btn_cb, LV_EVENT_CLICKED, NULL);
    lv_obj_t* lbl1 = lv_label_create(tab_btn_enroll);
    lv_label_set_text(lbl1, LV_SYMBOL_PLUS " Register");
    lv_obj_set_style_text_color(lbl1, lv_color_white(), 0);
    lv_obj_set_style_text_font(lbl1, &lv_font_montserrat_12, 0);
    lv_obj_center(lbl1);
    
    tab_btn_manage = lv_btn_create(tab_bar);
    lv_obj_set_size(tab_btn_manage, 102, 26);
    lv_obj_set_pos(tab_btn_manage, 212, 2);
    lv_obj_set_style_bg_color(tab_btn_manage, lv_palette_main(LV_PALETTE_GREY), 0);
    lv_obj_add_event_cb(tab_btn_manage, tab_btn_cb, LV_EVENT_CLICKED, NULL);
    lv_obj_t* lbl2 = lv_label_create(tab_btn_manage);
    lv_label_set_text(lbl2, LV_SYMBOL_LIST " Manage");
    lv_obj_set_style_text_color(lbl2, lv_color_white(), 0);
    lv_obj_set_style_text_font(lbl2, &lv_font_montserrat_12, 0);
    lv_obj_center(lbl2);
    
    recognize_panel = lv_obj_create(main_page);
    lv_obj_set_size(recognize_panel, 320, 210);
    lv_obj_set_pos(recognize_panel, 0, 30);
    lv_obj_set_style_bg_color(recognize_panel, lv_color_hex(0x1E1E1E), 0);
    lv_obj_set_style_border_width(recognize_panel, 0, 0);
    lv_obj_remove_flag(recognize_panel, LV_OBJ_FLAG_SCROLLABLE);
    
    recog_cam_img = lv_img_create(recognize_panel);
    lv_obj_set_pos(recog_cam_img, 60, 10);
    lv_obj_set_size(recog_cam_img, 200, 120);
    lv_img_set_src(recog_cam_img, &img_dsc);
    
    lv_obj_t* cam_hint = lv_label_create(recognize_panel);
    lv_label_set_text(cam_hint, LV_SYMBOL_VIDEO " Camera");
    lv_obj_set_style_text_color(cam_hint, lv_color_hex(0x666666), 0);
    lv_obj_set_pos(cam_hint, 130, 55);
    
    recog_result_label = lv_label_create(recognize_panel);
    lv_label_set_text(recog_result_label, "Waiting for face...");
    lv_obj_set_style_text_color(recog_result_label, lv_color_hex(0xAAAAAA), 0);
    lv_obj_set_style_text_font(recog_result_label, &lv_font_montserrat_20, 0);
    lv_obj_set_pos(recog_result_label, 40, 140);
    
    recog_status_label = lv_label_create(recognize_panel);
    lv_label_set_text(recog_status_label, "Point camera at face");
    lv_obj_set_style_text_color(recog_status_label, lv_color_hex(0x888888), 0);
    lv_obj_set_style_text_font(recog_status_label, &lv_font_montserrat_14, 0);
    lv_obj_set_pos(recog_status_label, 90, 180);
    
    enroll_panel = lv_obj_create(main_page);
    lv_obj_set_size(enroll_panel, 320, 210);
    lv_obj_set_pos(enroll_panel, 0, 30);
    lv_obj_set_style_bg_color(enroll_panel, lv_color_hex(0x1E1E1E), 0);
    lv_obj_set_style_border_width(enroll_panel, 0, 0);
    lv_obj_remove_flag(enroll_panel, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_add_flag(enroll_panel, LV_OBJ_FLAG_HIDDEN);
    
    cam_img = lv_img_create(enroll_panel);
    lv_obj_set_pos(cam_img, 5, 5);
    lv_obj_set_size(cam_img, 200, 120);
    lv_img_set_src(cam_img, &img_dsc);
    
    name_textarea = lv_textarea_create(enroll_panel);
    lv_textarea_set_one_line(name_textarea, true);
    lv_textarea_set_max_length(name_textarea, NAME_MAX_LEN);
    lv_textarea_set_text(name_textarea, "");
    lv_textarea_set_placeholder_text(name_textarea, "Name...");
    lv_obj_set_size(name_textarea, 105, 30);
    lv_obj_set_pos(name_textarea, 210, 5);
    lv_obj_set_style_text_font(name_textarea, &lv_font_montserrat_14, 0);
    lv_obj_clear_flag(name_textarea, LV_OBJ_FLAG_CLICKABLE);
    
    status_label = lv_label_create(enroll_panel);
    lv_label_set_text(status_label, "Initializing...");
    lv_obj_set_style_text_color(status_label, lv_color_hex(0x00FF00), 0);
    lv_obj_set_style_text_font(status_label, &lv_font_montserrat_12, 0);
    lv_obj_set_pos(status_label, 210, 40);
    
    enroll_btn = lv_btn_create(enroll_panel);
    lv_obj_set_size(enroll_btn, 100, 30);
    lv_obj_set_pos(enroll_btn, 210, 60);
    lv_obj_set_style_bg_color(enroll_btn, lv_palette_main(LV_PALETTE_GREEN), 0);
    lv_obj_add_state(enroll_btn, LV_STATE_DISABLED);
    lv_obj_add_event_cb(enroll_btn, enroll_btn_cb, LV_EVENT_CLICKED, NULL);
    lv_obj_t* enroll_lbl = lv_label_create(enroll_btn);
    lv_label_set_text(enroll_lbl, LV_SYMBOL_OK " Register");
    lv_obj_set_style_text_font(enroll_lbl, &lv_font_montserrat_12, 0);
    lv_obj_center(enroll_lbl);
    
    kb = lv_btnmatrix_create(enroll_panel);
    lv_btnmatrix_set_map(kb, keyboard_map);
    lv_obj_set_size(kb, 310, 70);
    lv_obj_set_pos(kb, 5, 130);
    lv_obj_set_style_text_font(kb, &lv_font_montserrat_14, 0);
    lv_btnmatrix_set_one_checked(kb, true);
    lv_obj_clear_flag(kb, LV_OBJ_FLAG_CLICK_FOCUSABLE);
    for (int i = 0; i < 28; i++) {
        lv_btnmatrix_set_btn_ctrl(kb, i, LV_BTNMATRIX_CTRL_NO_REPEAT);
    }
    lv_obj_add_event_cb(kb, kb_event_cb, LV_EVENT_VALUE_CHANGED, NULL);
    
    manage_panel = lv_obj_create(main_page);
    lv_obj_set_size(manage_panel, 320, 210);
    lv_obj_set_pos(manage_panel, 0, 30);
    lv_obj_set_style_bg_color(manage_panel, lv_color_hex(0x1E1E1E), 0);
    lv_obj_set_style_border_width(manage_panel, 0, 0);
    lv_obj_remove_flag(manage_panel, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_add_flag(manage_panel, LV_OBJ_FLAG_HIDDEN);
    
    list_count_label = lv_label_create(manage_panel);
    lv_label_set_text(list_count_label, "Total: 0 faces");
    lv_obj_set_style_text_color(list_count_label, lv_color_white(), 0);
    lv_obj_set_style_text_font(list_count_label, &lv_font_montserrat_14, 0);
    lv_obj_set_pos(list_count_label, 5, 5);
    
    face_list = lv_list_create(manage_panel);
    lv_obj_set_size(face_list, 310, 130);
    lv_obj_set_pos(face_list, 5, 25);
    lv_obj_set_style_bg_color(face_list, lv_color_hex(0x2D2D2D), 0);
    lv_obj_set_style_border_color(face_list, lv_color_hex(0x444444), 0);
    
    selected_name_label = lv_label_create(manage_panel);
    lv_label_set_text(selected_name_label, "Select a face");
    lv_obj_set_style_text_color(selected_name_label, lv_color_hex(0xAAAAAA), 0);
    lv_obj_set_style_text_font(selected_name_label, &lv_font_montserrat_12, 0);
    lv_obj_set_pos(selected_name_label, 5, 165);
    
    delete_btn = lv_btn_create(manage_panel);
    lv_obj_set_size(delete_btn, 90, 30);
    lv_obj_set_pos(delete_btn, 220, 165);
    lv_obj_set_style_bg_color(delete_btn, lv_palette_main(LV_PALETTE_RED), 0);
    lv_obj_add_state(delete_btn, LV_STATE_DISABLED);
    lv_obj_add_event_cb(delete_btn, delete_btn_cb, LV_EVENT_CLICKED, NULL);
    lv_obj_t* del_lbl = lv_label_create(delete_btn);
    lv_label_set_text(del_lbl, LV_SYMBOL_TRASH " Delete");
    lv_obj_set_style_text_font(del_lbl, &lv_font_montserrat_12, 0);
    lv_obj_center(del_lbl);
    
    lv_obj_add_event_cb(main_page, ui_event_Gesture, LV_EVENT_ALL, NULL);
    
    frame_timer = lv_timer_create(timer_frame_cb, 100, NULL);
    
#if LV_USE_SIMULATOR == 0
    if (!face_initialized) {
        const char* retinaface_path = "./model/retinaface.rknn";
        const char* mobilefacenet_path = "./model/mobilefacenet.rknn";
        
        if (face_recognition_init(retinaface_path, mobilefacenet_path) == 0) {
            face_initialized = true;
        } else {
            lv_label_set_text(status_label, "Init failed");
            lv_label_set_text(recog_status_label, "Init failed");
        }
    }
    
    // Always start camera when entering page (if model initialized)
    if (face_initialized) {
        start_face_enrollment();
        enrollment_active = true;
        face_detected = false;
        lv_label_set_text(status_label, "Ready");
        lv_label_set_text(recog_status_label, "Camera ready");
    }
#else
    lv_label_set_text(status_label, "Sim mode");
    lv_label_set_text(recog_status_label, "Sim mode - auto demo");
    enrollment_active = true;
    refresh_face_list();
#endif
    
    update_button_states();
    lv_scr_load_anim(main_page, LV_SCR_LOAD_ANIM_MOVE_RIGHT, 100, 0, true);
}

void ui_FaceRegPage_deinit(void) {
    if (frame_timer) {
        lv_timer_pause(frame_timer);
        lv_timer_delete(frame_timer);
        frame_timer = NULL;
    }

#if LV_USE_SIMULATOR == 0
    if (enrollment_active) {
        enrollment_active = false;
        stop_face_enrollment();
    }
#else
    if (sim_recog_timer) {
        lv_timer_delete(sim_recog_timer);
        sim_recog_timer = NULL;
    }
#endif
    
    if (img_data_buf) {
        free(img_data_buf);
        img_data_buf = NULL;
        img_dsc.data = NULL;
    }
}
