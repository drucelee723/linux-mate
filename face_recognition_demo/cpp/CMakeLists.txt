cmake_minimum_required(VERSION 3.10)

project(face_recognition_demo)

add_definitions(-DRV1106_1103)

set(YOLO5_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../yolov5_demo/cpp")
set(LIBRKNNRT "${YOLO5_PATH}/3rdparty/rknpu2/Linux/armhf-uclibc/librknnmrt.so")

message(STATUS "LIB_RKNNRT = ${LIBRKNNRT}")

set(OpenCV_DIR "${YOLO5_PATH}/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_library(faceRecogCore STATIC
    retinaface.cc
    face_recognition_c_interface.cc
)

target_link_libraries(faceRecogCore
    ${LIBRKNNRT}
    ${OpenCV_LIBS}
)

target_include_directories(faceRecogCore PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${YOLO5_PATH}/3rdparty/rknpu2/include
    ${YOLO5_PATH}/3rdparty/allocator/dma
    ${YOLO5_PATH}/utils
    ${OpenCV_INCLUDE_DIRS}
)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(faceRecogCore Threads::Threads)
