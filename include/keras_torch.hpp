// ============================================================================
//  keras_torch.hpp —— LibTorch 后端的单行入口
//
//  用法：项目的附加包含目录里同时放两个路径
//      ..\..\keras-torch\include
//      ..\..\keras-cpp\include
//  然后代码里只改一行：
//      #include <keras_torch.hpp>     // LibTorch 版（~115 ms/step）
//      #include <keras/keras.hpp>     // 手写版（~268 ms/step）
//
//  两套 API 完全一致（Sequential / add / compile / fit / evaluate / predict /
//  BestModel / imp ...），源码不需要任何改动。
//
//  注意：
//    * 这个头文件只在 MSVC + LibTorch 环境下有意义；
//    * C++ 标准必须是 C++20（LibTorch 2.13 的要求）；
//    * 运行期需要 torch_cpu.dll / c10.dll / libiomp5md.dll 等。
//      程序启动前导入表就解析了，所以「在代码里加搜索路径」来不及帮忙——
//      请用 keras-torch\copy_dlls.bat 把 DLL 拷到 exe 所在目录（一次性），
//      或者把 C:\libtorch\lib 加进 PATH。
// ============================================================================
#pragma once

// ---------------------------------------------------------------------------
// 1) 自动链接（省掉项目设置里"附加依赖项"那一步）
// ---------------------------------------------------------------------------
#ifndef KERAS_TORCH_LIB_DIR
#  define KERAS_TORCH_LIB_DIR "C:\\libtorch\\lib"
#endif

#if defined(_MSC_VER)
#  if defined(_DEBUG) || !defined(NDEBUG)
#    pragma message("keras_torch: 注意 —— LibTorch 官方 Windows 包是 Release(/MD)，Debug 构建可能链接失败")
#  endif
#  pragma comment(lib, KERAS_TORCH_LIB_DIR "\\torch.lib")
#  pragma comment(lib, KERAS_TORCH_LIB_DIR "\\torch_cpu.lib")
#  pragma comment(lib, KERAS_TORCH_LIB_DIR "\\c10.lib")

#endif

// ---------------------------------------------------------------------------
// 2) C++ 标准检查（LibTorch 2.13 需要 C++20）
// ---------------------------------------------------------------------------
#if defined(_MSVC_LANG) && (_MSVC_LANG < 202002L)
#  error "keras_torch.hpp 需要 C++20：请在项目属性里把 C++ 语言标准改成 ISO C++20，或编译时加 /std:c++20"
#endif

// ---------------------------------------------------------------------------
// 3) 把 LibTorch 的 DLL 目录登记到运行期搜索路径（必须在任何 torch 调用之前）
// ---------------------------------------------------------------------------
#ifndef _WIN32
#  error "keras-torch 目前只支持 Windows + MSVC"
#else
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>

namespace keras_torch_detail {
inline void register_dll_dir() {
    static bool done = false;
    if (done) return;
    done = true;
    // AddDllDirectory 需要先在进程级打开 USER_DIRECTORY 搜索开关
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                             LOAD_LIBRARY_SEARCH_USER_DIRS);
    wchar_t buf[MAX_PATH];
    const char* dir = KERAS_TORCH_LIB_DIR;
    MultiByteToWideChar(CP_ACP, 0, dir, -1, buf, MAX_PATH);
    AddDllDirectory(buf);
}
}  // namespace keras_torch_detail
#endif

// ---------------------------------------------------------------------------
// 4) 真正的主体
// ---------------------------------------------------------------------------
#include "keras/keras.hpp"     // keras-torch 自己那份（同目录下）

namespace keras {
// 供用户显式调用（可选；库内部第一次 build/compile 时也会自动调）
inline void use_libtorch_threads(int n) { set_num_threads(n); }
}  // namespace keras

// 静态初始化：把 DLL 目录登记好（此时 DLL 还没被加载，安全）
namespace {
const bool kKerasTorchDllDirRegistered = (keras_torch_detail::register_dll_dir(), true);
}
