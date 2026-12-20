// ============================================================================
//  keras-torch : metrics.hpp
//
//  评估指标：名字 -> 标量。名字与 keras-cpp 的 get_metric 一致
//  （accuracy / acc / categorical_accuracy / sparse_categorical_accuracy / mae / mse）。
//  指标只在 batch 结束后算一次，不进计算图（detach）。
// ============================================================================
#pragma once

#include <string>

#include "torch_backend.hpp"
#include "losses.hpp"

namespace keras {
namespace kt {

inline float binary_accuracy_value(const torch::Tensor& pred, const torch::Tensor& target) {
    auto p = pred.detach();
    auto t = broadcast_target(p, target.detach());
    auto pi = p > 0.5f;
    auto ti = t >= 0.5f;
    return pi.eq(ti).to(torch::kFloat32).mean().item<float>();
}

inline float accuracy_value(const torch::Tensor& pred, const torch::Tensor& target) {
    auto p = pred.detach();
    auto t = target.detach();
    if (p.dim() == 1 || (p.dim() == 2 && p.size(1) == 1)) {
        return binary_accuracy_value(p, t);
    }
    if (p.dim() == 2) {
        auto pi = p.argmax(1);
        auto ti = (t.dim() == 2 && t.size(1) > 1) ? t.argmax(1) : t.to(torch::kLong).flatten();
        return pi.eq(ti).to(torch::kFloat32).mean().item<float>();
    }
    if (p.dim() == 4) {  // (N,C,H,W)：逐位置比较，兼容分割任务
        if (p.size(1) == 1) return binary_accuracy_value(p, t);
        auto pi = p.argmax(1);  // (N,H,W)
        auto ti = t.to(torch::kLong);
        if (ti.dim() == 1) ti = ti.view({ti.size(0), 1, 1}).expand_as(pi);
        else if (ti.dim() == 2) ti = ti.unsqueeze(1).expand_as(pi);
        return pi.eq(ti).to(torch::kFloat32).mean().item<float>();
    }
    auto pi = p.argmax(p.dim() - 1);
    auto ti = t.to(torch::kLong);
    return pi.eq(ti).to(torch::kFloat32).mean().item<float>();
}

inline float metric_value(const std::string& raw_name, const torch::Tensor& pred,
                          const torch::Tensor& target) {
    const std::string n = norm_name(raw_name);
    if (n == "binaryaccuracy") return binary_accuracy_value(pred, target);
    if (n == "accuracy" || n == "acc" || n == "categoricalaccuracy" ||
        n == "sparsecategoricalaccuracy")
        return accuracy_value(pred, target);
    if (n == "mae" || n == "meanabsoluteerror")
        return torch::l1_loss(pred.detach(), broadcast_target(pred.detach(), target.detach()))
            .item<float>();
    if (n == "mse" || n == "meansquarederror")
        return torch::mse_loss(pred.detach(), broadcast_target(pred.detach(), target.detach()))
            .item<float>();
    throw std::runtime_error("Unknown metric: '" + raw_name +
                             "'. Available: accuracy, categorical_accuracy, "
                             "sparse_categorical_accuracy, mae, mse");
}

inline void validate_metric_name(const std::string& raw_name) {
    const std::string n = norm_name(raw_name);
    static const char* ok[] = {"accuracy", "acc", "categoricalaccuracy",
                               "sparsecategoricalaccuracy", "binaryaccuracy", "mae",
                               "meanabsoluteerror", "mse", "meansquarederror"};
    for (const char* k : ok)
        if (n == k) return;
    throw std::runtime_error("Unknown metric: '" + raw_name +
                             "'. Available: accuracy, categorical_accuracy, "
                             "sparse_categorical_accuracy, mae, mse");
}

// 越大越好的指标（BestModel / EarlyStop 的 mode 判定用）
inline bool metric_higher_is_better(const std::string& name) {
    const std::string n = norm_name(name);
    return n.find("acc") != std::string::npos;
}

}  // namespace kt
}  // namespace keras
