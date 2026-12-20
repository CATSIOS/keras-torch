# ============================================================================
#  keras-torch : CMakeLists.txt
#
#  用法（二选一）：
#    cmake -S . -B build-cmake -DCMAKE_PREFIX_PATH="C:/libtorch" ^
#          -DKERAS_CPP_INCLUDE="C:/.../keras-cpp/include"
#    cmake --build build-cmake --config Release
#
#  依赖：
#    * LibTorch 2.x（CPU 版就够）—— 头文件要求 C++20
#    * keras-cpp 的 include 目录（只借用 tensor/npy/io/datasets/initializers）
# ============================================================================
cmake_minimum_required(VERSION 3.20)
project(keras_torch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- LibTorch ----
if(NOT DEFINED Torch_DIR AND EXISTS "C:/libtorch/share/cmake/Torch")
    set(Torch_DIR "C:/libtorch/share/cmake/Torch" CACHE PATH "LibTorch cmake package")
endif()
find_package(Torch REQUIRED)
message(STATUS "LibTorch: ${TORCH_LIBRARIES}")

# ---- keras-cpp 的 include（数据层复用） ----
if(NOT DEFINED KERAS_CPP_INCLUDE)
    set(KERAS_CPP_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../keras-cpp/include"
        CACHE PATH "keras-cpp 的 include 目录")
endif()
if(NOT EXISTS "${KERAS_CPP_INCLUDE}/keras/tensor.hpp")
    message(FATAL_ERROR "KERAS_CPP_INCLUDE 不指向 keras-cpp/include（找不到 keras/tensor.hpp）：${KERAS_CPP_INCLUDE}")
endif()

# ---- 头文件库 ----
add_library(keras_torch INTERFACE)
target_include_directories(keras_torch INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${KERAS_CPP_INCLUDE}")
target_link_libraries(keras_torch INTERFACE ${TORCH_LIBRARIES})
if(MSVC)
    target_compile_options(keras_torch INTERFACE
        /utf-8 /EHsc /MD /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /bigobj)
endif()

# ---- 测试 / 基准 ----
add_executable(test_user    tests/test_user.cpp)
add_executable(test_api     tests/test_api.cpp)
add_executable(test_parity  tests/test_parity.cpp)
add_executable(bench_step   tests/bench_step.cpp)
foreach(t test_user test_api test_parity bench_step)
    target_link_libraries(${t} PRIVATE keras_torch)
endforeach()

# gen_ref 只用 keras-cpp（不链接 torch）：生成对拍用的 .npy
add_executable(gen_ref tests/gen_ref.cpp)
target_include_directories(gen_ref PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${KERAS_CPP_INCLUDE}")
if(MSVC)
    target_compile_options(gen_ref PRIVATE /utf-8 /EHsc /MD /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
endif()

# Windows 上把 libtorch 的 DLL 拷到输出目录，省得每次改 PATH
if(WIN32)
    foreach(t test_user test_api test_parity bench_step)
        add_custom_command(TARGET ${t} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:torch>" "$<TARGET_FILE_DIR:${t}>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:torch_cpu>" "$<TARGET_FILE_DIR:${t}>")
    endforeach()
endif()
