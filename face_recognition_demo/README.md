# Face Recognition Demo

人脸识别模块，支持人脸录入功能。

## 功能

- RetinaFace 人脸检测
- MobileFaceNet 人脸特征提取（128维特征向量）
- 键盘输入英文名字
- 人脸数据库保存/加载

## 文件结构

```
face_recognition_demo/
├── cpp/
│   ├── face_recognition_c_interface.h/cc  C接口
│   ├── retinaface.h/cc                    人脸检测模型
│   ├── mobilefacenet.h/cc                 人脸特征提取模型
│   ├── CMakeLists.txt
│   ├── toolchain.cmake
│   ├── 3rdparty/                          RKNN/OpenCV库
│   ├── lib/                               OpenCV库
│   └── utils/                             工具函数
└── model/
    ├── retinaface.rknn                    RetinaFace模型（需自行准备）
    └── mobilefacenet.rknn                 MobileFaceNet模型（需自行准备）
```

## 模型准备

需要将RetinaFace和MobileFaceNet转换为RKNN格式并放入model目录：

1. **RetinaFace**: 输入640x640 RGB，输出人脸框和关键点
2. **MobileFaceNet**: 输入112x112 RGB人脸，输出128维特征向量

## 编译

编译到开发板（需要在DeskBot_demo中编译）：

```bash
cd Demo/DeskBot_demo
mkdir -p build && cd build
cmake .. -DTARGET_ARM=ON
make -j$(nproc)
```

## 使用

1. 在主页面滑动到第三页，点击"Face"按钮进入人脸录入页面
2. 使用屏幕键盘输入英文名字
3. 摄像头会自动检测人脸
4. 当检测到人脸时，点击"Save"按钮保存

## API 接口

```c
int face_recognition_init(const char* retinaface_model_path, 
                          const char* mobilefacenet_model_path);

int start_face_enrollment(void);
void stop_face_enrollment(void);

int face_enrollment_save(const char* name);

int face_database_save(const char* db_path);
int face_database_load(const char* db_path);
int face_database_get_count(void);
```

## 注意事项

- 此模块仅在ARM目标设备上工作（需要RKNN和OpenCV库）
- x86仿真模式下会跳过人脸识别功能
- 人脸数据库存储在 `./face_database.bin`
