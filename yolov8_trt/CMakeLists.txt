cmake_minimum_required(VERSION 3.15)
project(YOLOv8_TRT)

# Export compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_TYPE Debug)

# C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compilation options
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

# Find OpenCV
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
else()
    message(FATAL_ERROR "OpenCV not found!")
endif()

# Find CUDA
find_package(CUDA REQUIRED)
if(CUDA_FOUND)
    message(STATUS "CUDA version: ${CUDA_VERSION}")
    message(STATUS "CUDA include dirs: ${CUDA_INCLUDE_DIRS}")
    message(STATUS "CUDA libraries: ${CUDA_LIBRARIES}")
else()
    message(FATAL_ERROR "CUDA not found!")
endif()

# Find fmt
find_package(fmt REQUIRED)

# TensorRT path (adjust according to actual installation path)
set(TENSORRT_DIR "/usr/local/TensorRT" CACHE PATH "TensorRT installation directory")
if(NOT EXISTS ${TENSORRT_DIR})
    # Try common installation paths
    if(EXISTS "/usr/include/x86_64-linux-gnu")
        set(TENSORRT_DIR "/usr")
    elseif(EXISTS "/usr/local/cuda/targets/aarch64-linux/include")
        set(TENSORRT_DIR "/usr")
    else()
        message(FATAL_ERROR "TensorRT not found. Please set TENSORRT_DIR")
    endif()
endif()
message(STATUS "TensorRT dir: ${TENSORRT_DIR}")

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    ${TENSORRT_DIR}/include
)

# Library directories
link_directories(
    ${TENSORRT_DIR}/lib
    ${CUDA_TOOLKIT_ROOT_DIR}/lib64
)

# Source files
set(SOURCES
    src/main.cpp
    src/yolov8_trt.cpp
)

# Generate executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Link libraries
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    nvinfer
    nvonnxparser
    cudart
    fmt::fmt
)

# Set runtime library search path
set_target_properties(${PROJECT_NAME} PROPERTIES
    INSTALL_RPATH "${TENSORRT_DIR}/lib"
    BUILD_RPATH "${TENSORRT_DIR}/lib"
)

# Install rules
install(TARGETS ${PROJECT_NAME} DESTINATION bin)

# Print configuration information
message(STATUS "==============================================")
message(STATUS "Project: ${PROJECT_NAME}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "CUDA version: ${CUDA_VERSION}")
message(STATUS "TensorRT: ${TENSORRT_DIR}")
message(STATUS "==============================================")
