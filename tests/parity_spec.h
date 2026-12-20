// ============================================================================
//  keras-torch : tests/parity_spec.h
//
//  层级对拍用的固定规格。gen_ref.cpp（keras-cpp 侧）和 test_parity.cpp
//  （keras-torch 侧）共用这一份，避免两边手写参数漂移。
//  命名规则：kXxx 是维度，kXxxNpy 是对应的 .npy 文件名（两边都用 keras-cpp 的 npy.hpp）。
// ============================================================================
#pragma once

namespace parity {

// ---- Conv2D：2 张 8x8x3 的图，kernel 3x3、stride 1、same、relu ----
constexpr int kConvN = 2, kConvH = 8, kConvW = 8, kConvC = 3, kConvF = 4;

// ---- Dense：4 行、6 个特征 -> 5 个输出，relu ----
constexpr int kDenseN = 4, kDenseIn = 6, kDenseOut = 5;

// ---- MaxPooling2D：复用 Conv2D 的输出（2 x 8 x 8 x 4），pool 2x2 ----
// ---- BatchNormalization：4 行、6 个特征，推理模式（用 moving 统计量） ----
constexpr int kBnN = 4, kBnC = 6;

// ---- Flatten + Dense：把 Conv2D 的输出压平再走 5 个输出（检验 NHWC 压平顺序） ----
constexpr int kFlatOut = 5;

constexpr const char* kConvKernelNpy = "conv_kernel.npy";   // (kh, kw, in, out)
constexpr const char* kConvBiasNpy = "conv_bias.npy";       // (out)
constexpr const char* kConvInNpy = "conv_in.npy";           // (N, H, W, C)
constexpr const char* kConvOutNpy = "conv_out.npy";         // (N, H, W, F)
constexpr const char* kDenseKernelNpy = "dense_kernel.npy"; // (in, out)
constexpr const char* kDenseBiasNpy = "dense_bias.npy";     // (out)
constexpr const char* kDenseInNpy = "dense_in.npy";         // (N, in)
constexpr const char* kDenseOutNpy = "dense_out.npy";       // (N, out)
constexpr const char* kPoolInNpy = "pool_in.npy";           // (N, H, W, C)
constexpr const char* kPoolOutNpy = "pool_out.npy";         // (N, H/2, W/2, C)
constexpr const char* kBnGammaNpy = "bn_gamma.npy";
constexpr const char* kBnBetaNpy = "bn_beta.npy";
constexpr const char* kBnMeanNpy = "bn_moving_mean.npy";
constexpr const char* kBnVarNpy = "bn_moving_var.npy";
constexpr const char* kBnInNpy = "bn_in.npy";
constexpr const char* kBnOutNpy = "bn_out.npy";
constexpr const char* kFlatDenseKernelNpy = "flat_dense_kernel.npy";
constexpr const char* kFlatDenseBiasNpy = "flat_dense_bias.npy";
constexpr const char* kFlatOutNpy = "flat_out.npy";

}  // namespace parity
