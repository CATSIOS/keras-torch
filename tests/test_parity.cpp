// ============================================================================
//  keras-torch : tests/test_parity.cpp   ——   **用 keras-torch 编译**
//
//  层级对拍：读 gen_ref.cpp（keras-cpp 侧）留下的权重 + 输入 + 参考输出，
//  在 keras-torch 里用同样的权重跑一遍，逐层比相对误差。
//
//  覆盖 Conv2D / Dense / MaxPooling2D / BatchNormalization，
//  外加一条 “Conv2D -> Flatten -> Dense” 的链路（专门校验 NHWC 压平顺序
//  和 keras-cpp 一致，否则后面接 Dense 的权重就对不上了）。
//
//  用法：gen_ref.exe 先跑一次生成 .npy，然后 test_parity.exe 在本目录下运行。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include <keras/keras.hpp>

#include "parity_spec.h"

using namespace keras;

namespace {

int g_failures = 0;

Tensor npy(const char* name) { return load_npy(std::string(name)); }

// 相对误差 = max|got - ref| / max|ref|（归一化到参考输出的峰值）
void compare(const char* label, const Tensor& got, const Tensor& ref, double tol = 1e-5) {
    if (got.shape != ref.shape) {
        std::cout << "[FAIL] " << label << ": shape " << shape_to_string(got.shape)
                  << " != ref " << shape_to_string(ref.shape) << "\n";
        ++g_failures;
        return;
    }
    double max_abs = 0.0, peak = 0.0;
    int bad = 0;
    for (int i = 0; i < got.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        max_abs = std::max(max_abs, d);
        peak = std::max(peak, std::fabs(static_cast<double>(ref[i])));
        if (d > tol * std::max(1.0, std::fabs(static_cast<double>(ref[i])))) ++bad;
    }
    const double rel = max_abs / std::max(peak, 1e-12);
    const bool ok = rel < tol;
    if (!ok) ++g_failures;
    std::cout << (ok ? "[ OK ] " : "[FAIL] ") << label << "  max_abs=" << std::scientific
              << max_abs << "  rel=" << rel << "  tol=" << tol
              << "  元素越界数=" << bad << " / " << got.size() << std::defaultfloat << "\n";
}

// keras 的 Conv2D kernel 是 (kh, kw, in, out)，torch 要 (out, in, kh, kw)
Tensor conv_kernel_to_torch(const Tensor& k) {
    const int kh = k.dim(0), kw = k.dim(1), cin = k.dim(2), cout = k.dim(3);
    Tensor t({cout, cin, kh, kw});
    for (int o = 0; o < cout; ++o)
        for (int i = 0; i < cin; ++i)
            for (int y = 0; y < kh; ++y)
                for (int x = 0; x < kw; ++x) t(o, i, y, x) = k(y, x, i, o);
    return t;
}

// keras 的 Dense kernel 是 (in, out)，torch 的 Linear.weight 是 (out, in)
Tensor dense_kernel_to_torch(const Tensor& k) {
    const int in = k.dim(0), out = k.dim(1);
    Tensor t({out, in});
    for (int o = 0; o < out; ++o)
        for (int i = 0; i < in; ++i) t(o, i) = k(i, o);
    return t;
}

}  // namespace

int main() {
    std::cout << "test_parity (keras-torch side)\n";

    // ------------------------------------------------------------------
    // Conv2D
    // ------------------------------------------------------------------
    {
        LayerPtr conv = Conv2D(parity::kConvF, {3, 3}, {1, 1}, "same", "relu");
        conv->build({parity::kConvH, parity::kConvW, parity::kConvC});
        auto ps = conv->params();
        kt::assign_param(ps[0].tensor, conv_kernel_to_torch(npy(parity::kConvKernelNpy)));
        kt::assign_param(ps[1].tensor, npy(parity::kConvBiasNpy));

        Tensor x = npy(parity::kConvInNpy);
        auto y = conv->forward(kt::view_torch(x), false);
        compare("Conv2D(same, relu)", kt::to_keras(y, kt::keras_shape_of(y)),
                npy(parity::kConvOutNpy));
    }

    // ------------------------------------------------------------------
    // Dense
    // ------------------------------------------------------------------
    {
        LayerPtr dense = Dense(parity::kDenseOut, "relu");
        dense->build({parity::kDenseIn});
        auto ps = dense->params();
        kt::assign_param(ps[0].tensor, dense_kernel_to_torch(npy(parity::kDenseKernelNpy)));
        kt::assign_param(ps[1].tensor, npy(parity::kDenseBiasNpy));

        Tensor x = npy(parity::kDenseInNpy);
        auto y = dense->forward(kt::view_torch(x), false);
        compare("Dense(relu)", kt::to_keras(y, kt::keras_shape_of(y)), npy(parity::kDenseOutNpy));
    }

    // ------------------------------------------------------------------
    // MaxPooling2D
    // ------------------------------------------------------------------
    {
        LayerPtr pool = MaxPooling2D({2, 2});
        pool->build({parity::kConvH, parity::kConvW, parity::kConvF});
        Tensor x = npy(parity::kPoolInNpy);
        auto y = pool->forward(kt::view_torch(x), false);
        compare("MaxPooling2D(2x2)", kt::to_keras(y, kt::keras_shape_of(y)),
                npy(parity::kPoolOutNpy));
    }

    // ------------------------------------------------------------------
    // BatchNormalization（推理模式：moving_mean / moving_var）
    // ------------------------------------------------------------------
    {
        LayerPtr bn = BatchNormalization(0.99f, 1e-3f);
        bn->build({parity::kBnC});
        auto ps = bn->params();  // gamma, beta, moving_mean, moving_var
        kt::assign_param(ps[0].tensor, npy(parity::kBnGammaNpy));
        kt::assign_param(ps[1].tensor, npy(parity::kBnBetaNpy));
        kt::assign_param(ps[2].tensor, npy(parity::kBnMeanNpy));
        kt::assign_param(ps[3].tensor, npy(parity::kBnVarNpy));

        Tensor x = npy(parity::kBnInNpy);
        auto y = bn->forward(kt::view_torch(x), false);
        compare("BatchNormalization(eval)", kt::to_keras(y, kt::keras_shape_of(y)),
                npy(parity::kBnOutNpy));
    }

    // ------------------------------------------------------------------
    // Conv2D -> Flatten -> Dense（NHWC 压平顺序）
    // ------------------------------------------------------------------
    {
        LayerPtr conv = Conv2D(parity::kConvF, {3, 3}, {1, 1}, "same", "relu");
        conv->build({parity::kConvH, parity::kConvW, parity::kConvC});
        auto cps = conv->params();
        kt::assign_param(cps[0].tensor, conv_kernel_to_torch(npy(parity::kConvKernelNpy)));
        kt::assign_param(cps[1].tensor, npy(parity::kConvBiasNpy));

        LayerPtr flat = Flatten();
        flat->build({parity::kConvH, parity::kConvW, parity::kConvF});

        LayerPtr dense = Dense(parity::kFlatOut, "linear");
        dense->build({parity::kConvH * parity::kConvW * parity::kConvF});
        auto dps = dense->params();
        kt::assign_param(dps[0].tensor, dense_kernel_to_torch(npy(parity::kFlatDenseKernelNpy)));
        kt::assign_param(dps[1].tensor, npy(parity::kFlatDenseBiasNpy));

        Tensor x = npy(parity::kConvInNpy);
        auto t = conv->forward(kt::view_torch(x), false);
        t = flat->forward(t, false);
        t = dense->forward(t, false);
        compare("Conv2D->Flatten->Dense", kt::to_keras(t, kt::keras_shape_of(t)),
                npy(parity::kFlatOutNpy));
    }

    std::cout << (g_failures == 0 ? "PARITY OK\n" : "PARITY FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
