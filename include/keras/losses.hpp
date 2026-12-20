// ============================================================================
//  keras-torch : losses.hpp
//
//  损失函数：名字 -> torch 表达式。名字/别名与 keras-cpp 的 get_loss 一致。
//  全部用 torch 算子写，自动微分由 autograd 负责（不手写 backward）。
//
//  关于分类损失：Keras 的 sparse_categorical_crossentropy 作用在**概率**上
//  （最后一层是 softmax），所以这里走 nll_loss(log(clamp(p))) 而不是
//  cross_entropy（后者要求 logits）。这样和 keras-cpp 的语义、数值都对得上。
// ============================================================================
#pragma once

#include <limits>
#include <string>

#include "torch_backend.hpp"

namespace keras {
namespace kt {

inline torch::Tensor flatten_to_2d(const torch::Tensor& x) {
    if (x.dim() == 2) return x;
    return x.reshape({x.size(0), -1});
}

// 把 target 变成和 pred 同形状（逐元素损失用）
inline torch::Tensor broadcast_target(const torch::Tensor& pred, const torch::Tensor& target) {
    if (target.sizes() == pred.sizes()) return target;
    if (target.numel() == pred.numel()) return target.reshape(pred.sizes());
    return target;
}

inline torch::Tensor categorical_crossentropy(const torch::Tensor& pred, const torch::Tensor& target,
                                             bool from_logits = false) {
    auto p = flatten_to_2d(pred);
    auto t = target;
    if (t.dim() != 2) t = flatten_to_2d(t);
    else if (t.size(0) != p.size(0)) t = t.reshape({p.size(0), -1});
    if (from_logits) {
        return -(t * torch::log_softmax(p, 1)).sum(1).mean();
    }
    const double eps = 1e-7;
    auto logp = torch::log(p.clamp_min(eps));
    return -(t * logp).sum(1).mean();
}

inline torch::Tensor sparse_categorical_crossentropy(const torch::Tensor& pred,
                                                     const torch::Tensor& target,
                                                     bool from_logits = false) {
    auto p = flatten_to_2d(pred);
    auto t = target.to(torch::kLong).flatten();
    if (from_logits) {
        return torch::cross_entropy_loss(p, t);
    }
    const double eps = 1e-7;
    auto logp = torch::log(p.clamp_min(eps));
    return torch::nll_loss(logp, t);
}

inline torch::Tensor binary_crossentropy(const torch::Tensor& pred, const torch::Tensor& target,
                                        bool from_logits = false) {
    auto t = broadcast_target(pred, target);
    if (from_logits) {
        return torch::binary_cross_entropy_with_logits(pred, t);
    }
    const double eps = 1e-7;
    auto p = pred.clamp(eps, 1.0 - eps);
    return -(t * torch::log(p) + (1.0 - t) * torch::log(1.0 - p)).mean();
}

inline torch::Tensor compute_loss(const std::string& raw_name, const torch::Tensor& pred,
                                  const torch::Tensor& target, bool from_logits = false) {
    const std::string n = norm_name(raw_name);
    if (n == "mse" || n == "meansquarederror" || n == "l2" || n == "meansquared")
        return torch::mse_loss(pred, broadcast_target(pred, target));
    if (n == "mae" || n == "meanabsoluteerror" || n == "l1")
        return torch::l1_loss(pred, broadcast_target(pred, target));
    if (n == "huber") return torch::huber_loss(pred, broadcast_target(pred, target));
    if (n == "logcosh") {
        // log(cosh(pred - target)) 的数值稳定写法：|d| + log1p(exp(-2|d|)) - log(2)
        auto t = broadcast_target(pred, target);
        auto a = (pred - t).abs();
        return (a + torch::log1p(torch::exp(-2.0 * a)) - std::log(2.0)).mean();
    }
    if (n == "binarycrossentropy" || n == "bce") return binary_crossentropy(pred, target, from_logits);
    if (n == "categoricalcrossentropy" || n == "cce")
        return categorical_crossentropy(pred, target, from_logits);
    if (n == "sparsecategoricalcrossentropy" || n == "sparsecce" || n == "scc")
        return sparse_categorical_crossentropy(pred, target, from_logits);
    throw std::runtime_error(
        "Unknown loss: '" + raw_name +
        "'. Available: mse, mae, huber, log_cosh, binary_crossentropy, "
        "categorical_crossentropy, sparse_categorical_crossentropy");
}

// 名字合法性检查（compile 阶段就报错，别等训练到一半才发现拼错）
inline void validate_loss_name(const std::string& raw_name) {
    const std::string n = norm_name(raw_name);
    static const char* ok[] = {"mse",          "meansquarederror", "l2",
                               "meansquared",  "mae",              "meanabsoluteerror",
                               "l1",           "huber",            "logcosh",
                               "binarycrossentropy", "bce",        "categoricalcrossentropy",
                               "cce",          "sparsecategoricalcrossentropy", "sparsecce", "scc"};
    for (const char* k : ok)
        if (n == k) return;
    throw std::runtime_error(
        "Unknown loss: '" + raw_name +
        "'. Available: mse, mae, huber, log_cosh, binary_crossentropy, "
        "categorical_crossentropy, sparse_categorical_crossentropy");
}

inline bool loss_is_sparse_categorical(const std::string& raw_name) {
    const std::string n = norm_name(raw_name);
    return n == "sparsecategoricalcrossentropy" || n == "sparsecce" || n == "scc";
}

inline bool loss_is_categorical(const std::string& raw_name) {
    const std::string n = norm_name(raw_name);
    return n == "categoricalcrossentropy" || n == "cce";
}

}  // namespace kt

// ---------------------------------------------------------------------------
// Keras 风格损失配置对象：可直接传给 compile(opt, BinaryCrossentropy({.from_logits=true}))
// ---------------------------------------------------------------------------
struct LossSpec {
    std::string name;
    bool from_logits = false;
    LossSpec() = default;
    LossSpec(std::string n, bool logits = false) : name(std::move(n)), from_logits(logits) {}
    LossSpec(const char* n) : name(n ? n : ""), from_logits(false) {}
};

struct CrossentropyOptions {
    bool from_logits = false;
};

namespace losses {
inline LossSpec BinaryCrossentropy(CrossentropyOptions opts = {}) {
    return {"binary_crossentropy", opts.from_logits};
}
inline LossSpec CategoricalCrossentropy(CrossentropyOptions opts = {}) {
    return {"categorical_crossentropy", opts.from_logits};
}
inline LossSpec SparseCategoricalCrossentropy(CrossentropyOptions opts = {}) {
    return {"sparse_categorical_crossentropy", opts.from_logits};
}
inline LossSpec MeanSquaredError() { return {"mse", false}; }
inline LossSpec MeanAbsoluteError() { return {"mae", false}; }
inline LossSpec Huber() { return {"huber", false}; }
inline LossSpec LogCosh() { return {"log_cosh", false}; }
}  // namespace losses

inline LossSpec BinaryCrossentropy(CrossentropyOptions opts = {}) {
    return losses::BinaryCrossentropy(opts);
}
inline LossSpec CategoricalCrossentropy(CrossentropyOptions opts = {}) {
    return losses::CategoricalCrossentropy(opts);
}
inline LossSpec SparseCategoricalCrossentropy(CrossentropyOptions opts = {}) {
    return losses::SparseCategoricalCrossentropy(opts);
}

}  // namespace keras
