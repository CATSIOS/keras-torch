// ============================================================================
//  keras-torch : activations.hpp
//
//  激活函数：名字 -> torch 算子。名字集合与 keras-cpp 的 get_activation 一致
//  （linear / relu / sigmoid / tanh / softmax / elu / selu / softplus / softsign /
//    leaky_relu / swish / silu / hard_sigmoid / gelu / exponential），
//  于是模型配置在两边可以互相搬。
//
//  relu 默认走 in-place（torch::relu_）：卷积输出紧接着就是 relu，原地改省掉
//  一次 25MB 的分配 + 读写。这里的前向张量都是一次性的，不会有人再读旧值。
// ============================================================================
#pragma once

#include <string>

#include "torch_backend.hpp"

namespace keras {
namespace kt {

inline torch::Tensor activate(const std::string& raw_name, torch::Tensor x, bool inplace_relu = true) {
    const std::string n = norm_name(raw_name);
    if (n.empty() || n == "linear" || n == "none" || n == "identity") return x;

    if (n == "relu") return inplace_relu ? torch::relu_(x) : torch::relu(x);
    if (n == "sigmoid") return torch::sigmoid(x);
    if (n == "tanh") return torch::tanh(x);
    if (n == "softmax") return torch::softmax(x, channel_dim(x));
    if (n == "softplus") return torch::softplus(x);
    if (n == "softsign") return x / (1.0 + x.abs());
    if (n == "elu") return torch::elu(x, 1.0);
    if (n == "selu") return torch::selu(x);
    if (n == "gelu") return torch::gelu(x);
    if (n == "swish" || n == "silu") return torch::silu(x);
    if (n == "leakyrelu") return torch::leaky_relu(x, 0.3);
    if (n == "hardsigmoid") return torch::hardtanh(x * 0.2 + 0.5, 0.0, 1.0);
    if (n == "exponential") return torch::exp(x);
    throw std::runtime_error(
        "Unknown activation: '" + raw_name +
        "'. Available: linear, relu, sigmoid, tanh, softmax, elu, selu, softplus, softsign, "
        "leaky_relu, swish, silu, hard_sigmoid, gelu, exponential");
}

}  // namespace kt
}  // namespace keras
