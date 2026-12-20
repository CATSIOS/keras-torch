// ============================================================================
//  keras-torch : torch_backend.hpp
//
//  LibTorch 后端的地基：
//    * 全局初始化（线程数、denormal、interop 线程）
//    * keras::Tensor（NHWC，keras-cpp 语义） <-> torch::Tensor 的零拷贝/单拷贝转换
//    * 名字归一化、形状计算等小工具
//
//  内存布局约定（整个库只有这一条，必须记住）：
//    keras 侧            torch 侧（内部）                内存
//    (N, H, W, C)  4 维  (N, C, H, W) channels_last     NHWC 顺序（同一个字节序！）
//    (N, F)        2 维  (N, F)          contiguous     row-major
//    (N, T, F)     3 维  (N, T, F)       contiguous     row-major
//
//  为什么 4 维用 channels_last：
//    1) keras-cpp 的数据天生是 NHWC，channels_last 的 torch 张量直接把同一块内存
//       解释成 (N,C,H,W)，**一次拷贝都不用**（from_blob + 显式 strides）；
//    2) 实测（i5-12500H, 128 batch）：channels_last 80~90ms/step，
//       NCHW 115~120ms/step —— oneDNN 对 NHWC 输入有专门的优化路径；
//    3) Flatten 变成纯 view（permute(NHWC) 就是连续内存，reshape 不改数据），
//       于是压平后的特征顺序和 keras-cpp 的 NHWC 完全一致。
// ============================================================================
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#endif

#include <torch/torch.h>
#include <ATen/Parallel.h>

// keras-cpp 的数据层：Tensor / Shape / random / initializers 全部原样复用
#include <keras/tensor.hpp>
#include <keras/initializers.hpp>

namespace keras {

// ---------------------------------------------------------------------------
// 全局配置
// ---------------------------------------------------------------------------
namespace kt {

// 内部张量类型：float32（keras-cpp 的 Tensor 就是 float32）
inline torch::TensorOptions f32() { return torch::TensorOptions().dtype(torch::kFloat32); }

// 线程数默认值：
//   4P+8E 这类混合架构上，4 个线程跑 P 核最快（实测 80ms vs 8 线程 100ms：
//   多出来的线程会被调度到 E 核，反而把关键路径拖慢）。
//   非混合架构上按 hc/4 放大，最少 4。
//   想覆盖就设环境变量 KERAS_TORCH_THREADS，或者调 keras::set_num_threads()。
// 读环境变量（MSVC 下用 _dupenv_s，避免 C4996 被 SDL 检查判为错误）
inline int env_int(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf) {
        const int v = std::atoi(buf);
        std::free(buf);
        if (v > 0) return v;
    }
#else
    const char* e = std::getenv(name);
    if (e && *e) { const int v = std::atoi(e); if (v > 0) return v; }
#endif
    return 0;
}

inline int default_threads() {
    const int n = env_int("KERAS_TORCH_THREADS");
    if (n > 0) return n;
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 4;
    if (hc <= 8) return static_cast<int>(hc);
    return static_cast<int>(hc / 4 < 4 ? 4 : hc / 4);
}

// 只初始化一次；重复调用无害。
//
// 关于线程数：libtorch 在第一次跑并行算子时会“懒初始化”线程池。所以
//   * 必须在第一个 torch 算子之前设置（build/compile/fit 开头都会调这里）；
//   * 不要先 at::init_num_threads() 再把 12 线程的池“缩小”到 4 —— 实测那样会让
//     oneDNN 的线程池处于次优状态（同一份网络 4 线程从 80ms 掉到 135ms）。
inline void init_once(int threads = -1) {
    static bool done = false;
    if (done) return;
    done = true;
    try {
        torch::set_num_interop_threads(1);  // JIT/interop 线程对本库没用
    } catch (...) {
        // 已经被别的代码设过了：忽略
    }
    torch::set_num_threads(threads > 0 ? threads : default_threads());
}

inline bool initialized() {
    static bool inited = (init_once(), true);
    return inited;
}

// ---------------------------------------------------------------------------
// 名字归一化： "sparse_categorical_crossentropy" -> "sparsecategoricalcrossentropy"
// ---------------------------------------------------------------------------
inline std::string norm_name(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (char c : s) {
        if (c == ' ' || c == '-' || c == '_' || c == '\t') continue;
        o += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return o;
}

inline std::string shape_to_csv(const Shape& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) o += ",";
        o += std::to_string(s[i]);
    }
    return o;
}

inline Shape shape_from_csv(const std::string& s) {
    Shape out;
    std::string cur;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == ',') {
            if (!cur.empty()) out.push_back(std::atoi(cur.c_str()));
            cur.clear();
        } else {
            cur += s[i];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// keras::Tensor -> torch::Tensor
//
// 4 维：**零拷贝**。NHWC 的连续内存正好是 channels_last 的 (N,C,H,W)，
//       用显式 strides 建一个视图即可；调用方必须保证 src 在整个前向/反向期间活着。
// 2/3 维：同样零拷贝（row-major 一致）。
// ---------------------------------------------------------------------------
inline torch::Tensor view_torch(const Tensor& src) {
    initialized();
    if (src.rank() == 4) {
        const int64_t n = src.dim(0), h = src.dim(1), w = src.dim(2), c = src.dim(3);
        const std::vector<int64_t> sizes{n, c, h, w};
        const std::vector<int64_t> strides{h * w * c, 1, w * c, c};  // channels_last
        return torch::from_blob(const_cast<float*>(src.ptr()), sizes, strides, f32());
    }
    std::vector<int64_t> sizes;
    sizes.reserve(static_cast<size_t>(src.rank()));
    for (int d : src.shape) sizes.push_back(d);
    return torch::from_blob(const_cast<float*>(src.ptr()), sizes, f32());
}

// 由 keras 的“不含 batch 的输入形状”推出内部 torch 张量的 (sizes, strides)。
// 4 维输入 {H,W,C} -> sizes {C,H,W}, strides {1, W*C, C}（channels_last）
inline void torch_sizes_strides(const Shape& ks, std::vector<int64_t>& sizes,
                                std::vector<int64_t>& strides, bool& channels_last) {
    channels_last = false;
    sizes.clear();
    strides.clear();
    if (ks.size() == 3) {
        const int64_t h = ks[0], w = ks[1], c = ks[2];
        sizes = {c, h, w};
        strides = {1, w * c, c};
        channels_last = true;
    } else {
        for (int d : ks) sizes.push_back(d);
        // 连续的 strides
        int64_t acc = 1;
        strides.resize(sizes.size());
        for (size_t i = sizes.size(); i-- > 0;) {
            strides[i] = acc;
            acc *= sizes[i];
        }
    }
}

// torch::Tensor -> keras::Tensor（NHWC 语义，输出形状 dshape 含 batch）
// 4 维时把 channels_last 的内存直接搬过来，就是 NHWC 顺序，一次 memcpy。
inline Tensor to_keras(const torch::Tensor& src, const Shape& dshape) {
    Tensor out(dshape);
    if (out.size() == 0) return out;
    if (src.dim() == 4) {
        auto nhwc = src.permute({0, 2, 3, 1}).contiguous();
        std::memcpy(out.ptr(), nhwc.data_ptr<float>(),
                    static_cast<size_t>(out.size()) * sizeof(float));
    } else {
        auto c = src.contiguous();
        std::memcpy(out.ptr(), c.data_ptr<float>(),
                    static_cast<size_t>(out.size()) * sizeof(float));
    }
    return out;
}

// 由内部 torch 输出张量的形状推出 keras 侧（含 batch）的形状
inline Shape keras_shape_of(const torch::Tensor& t) {
    Shape s;
    if (t.dim() == 4) {  // (N,C,H,W) -> (N,H,W,C)
        s = {static_cast<int>(t.size(0)), static_cast<int>(t.size(2)),
             static_cast<int>(t.size(3)), static_cast<int>(t.size(1))};
    } else {
        for (int64_t d : t.sizes()) s.push_back(static_cast<int>(d));
    }
    return s;
}

// 一个“特征轴”的下标：4 维是 1（NCHW），其它是最后一维
inline int64_t channel_dim(const torch::Tensor& t) {
    return t.dim() == 4 ? 1 : t.dim() - 1;
}

// ---------------------------------------------------------------------------
// 用 keras-cpp 的初始化器（同一套 RNG！）初始化 torch 参数
// ---------------------------------------------------------------------------
inline void assign_param(torch::Tensor& dst, const Tensor& src) {
    if (dst.numel() != src.size())
        throw std::runtime_error("assign_param: size mismatch " + std::to_string(dst.numel()) +
                                 " vs " + std::to_string(src.size()));
    {
        torch::NoGradGuard ng;
        auto flat = torch::from_blob(const_cast<float*>(src.ptr()),
                                     {static_cast<int64_t>(src.size())}, f32());
        dst.copy_(flat.reshape(dst.sizes()));
    }
}

// 一个 torch 张量 -> keras Tensor（同一顺序）
inline Tensor tensor_to_keras_flat(const torch::Tensor& t) {
    auto c = t.detach().contiguous().cpu();
    Shape s;
    for (int64_t d : c.sizes()) s.push_back(static_cast<int>(d));
    Tensor out(s);
    std::memcpy(out.ptr(), c.data_ptr<float>(), static_cast<size_t>(out.size()) * sizeof(float));
    return out;
}

inline void set_lr_on_torch_optimizer(torch::optim::Optimizer& opt, double lr) {
    // OptimizerOptions 基类就有虚函数 get_lr()/set_lr()，不用 dynamic_cast
    for (auto& group : opt.param_groups()) group.options().set_lr(lr);
}

inline double get_lr_from_torch_optimizer(torch::optim::Optimizer& opt) {
    if (opt.param_groups().empty()) return 0.0;
    return opt.param_groups()[0].options().get_lr();
}

}  // namespace kt

// 公开的线程数调节（>=1）。注意 libtorch 的线程池是进程级的。
inline void set_num_threads(int n) {
    if (n <= 0) return;
    torch::set_num_threads(n);
}

inline int num_threads() { return torch::get_num_threads(); }

}  // namespace keras
