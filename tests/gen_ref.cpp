// ============================================================================
//  keras-torch : tests/gen_ref.cpp   ——   **用 keras-cpp 编译**
//
//  作用：拿 keras-cpp（被测的“老实现”）跑一遍固定权重的四层，
//        把权重、输入、输出全部写成 .npy，供 test_parity.cpp（keras-torch 侧）
//        读进来做同一份计算，然后比相对误差。
//
//  编译（只 include keras-cpp，不碰 libtorch）：
//    cl /nologo /EHsc /std:c++17 /O2 /utf-8 /I ..\..\keras-cpp\include ^
//       gen_ref.cpp /Fe:gen_ref.exe
// ============================================================================
#include <cstdio>
#include <iostream>
#include <string>

#include <keras/tensor.hpp>
#include <keras/npy.hpp>
#include <keras/initializers.hpp>
#include <keras/layers.hpp>

#include "parity_spec.h"

using namespace keras;

namespace {

// 固定种子的“随机”权重/输入：两边都只是读文件，所以这里唯一要求是可复现
Tensor rand_tensor(Shape s, float stddev, unsigned seed) {
    random::set_seed(seed);
    return random::normal(s, 0.0f, stddev);
}

void dump(const std::string& name, const Tensor& t) {
    save_npy(name, t);
    std::cout << "  wrote " << name << " " << shape_to_string(t.shape) << "\n";
}

}  // namespace

int main() {
    std::cout << "gen_ref (keras-cpp side)\n";

    // ------------------------------------------------------------------
    // 1) Conv2D：same padding + relu
    // ------------------------------------------------------------------
    {
        LayerPtr conv = Conv2D(parity::kConvF, {3, 3}, {1, 1}, "same", "relu");
        conv->build({parity::kConvH, parity::kConvW, parity::kConvC});
        auto ws = conv->trainable_weights();  // {kernel (kh,kw,c,f), bias (f)}
        *ws[0] = rand_tensor({3, 3, parity::kConvC, parity::kConvF}, 0.5f, 11u);
        *ws[1] = rand_tensor({parity::kConvF}, 0.1f, 12u);

        Tensor x = rand_tensor({parity::kConvN, parity::kConvH, parity::kConvW, parity::kConvC},
                               0.7f, 13u);
        Tensor y = conv->forward(x, false);
        dump(parity::kConvKernelNpy, *ws[0]);
        dump(parity::kConvBiasNpy, *ws[1]);
        dump(parity::kConvInNpy, x);
        dump(parity::kConvOutNpy, y);

        // ---------------- Flatten + Dense（用 conv 的输出，检验 NHWC 压平顺序）----
        LayerPtr flat = Flatten();
        flat->build({parity::kConvH, parity::kConvW, parity::kConvF});
        Tensor xf = flat->forward(y, false);

        LayerPtr dense = Dense(parity::kFlatOut, "linear");
        dense->build({parity::kConvH * parity::kConvW * parity::kConvF});
        auto dw = dense->trainable_weights();
        *dw[0] = rand_tensor({parity::kConvH * parity::kConvW * parity::kConvF, parity::kFlatOut},
                             0.2f, 14u);
        *dw[1] = rand_tensor({parity::kFlatOut}, 0.1f, 15u);
        Tensor yf = dense->forward(xf, false);
        dump(parity::kFlatDenseKernelNpy, *dw[0]);
        dump(parity::kFlatDenseBiasNpy, *dw[1]);
        dump(parity::kFlatOutNpy, yf);

        // ---------------- MaxPooling2D（用 conv 的输出）--------------------
        LayerPtr pool = MaxPooling2D({2, 2});
        pool->build({parity::kConvH, parity::kConvW, parity::kConvF});
        Tensor yp = pool->forward(y, false);
        dump(parity::kPoolInNpy, y);
        dump(parity::kPoolOutNpy, yp);
    }

    // ------------------------------------------------------------------
    // 2) Dense
    // ------------------------------------------------------------------
    {
        LayerPtr dense = Dense(parity::kDenseOut, "relu");
        dense->build({parity::kDenseIn});
        auto ws = dense->trainable_weights();
        *ws[0] = rand_tensor({parity::kDenseIn, parity::kDenseOut}, 0.6f, 21u);
        *ws[1] = rand_tensor({parity::kDenseOut}, 0.1f, 22u);
        Tensor x = rand_tensor({parity::kDenseN, parity::kDenseIn}, 0.8f, 23u);
        Tensor y = dense->forward(x, false);
        dump(parity::kDenseKernelNpy, *ws[0]);
        dump(parity::kDenseBiasNpy, *ws[1]);
        dump(parity::kDenseInNpy, x);
        dump(parity::kDenseOutNpy, y);
    }

    // ------------------------------------------------------------------
    // 3) BatchNormalization（推理模式：用 moving 统计量）
    // ------------------------------------------------------------------
    {
        LayerPtr bn = BatchNormalization(0.99f, 1e-3f);
        bn->build({parity::kBnC});
        auto tw = bn->trainable_weights();        // {gamma, beta}
        auto ntw = bn->non_trainable_weights();   // {moving_mean, moving_var}
        *tw[0] = rand_tensor({parity::kBnC}, 0.3f, 31u);
        *tw[1] = rand_tensor({parity::kBnC}, 0.2f, 32u);
        *ntw[0] = rand_tensor({parity::kBnC}, 0.4f, 33u);
        for (auto& v : ntw[1]->data) v = 0.5f + std::abs(v);  // 方差必须为正

        Tensor x = rand_tensor({parity::kBnN, parity::kBnC}, 0.9f, 34u);
        Tensor y = bn->forward(x, false);
        dump(parity::kBnGammaNpy, *tw[0]);
        dump(parity::kBnBetaNpy, *tw[1]);
        dump(parity::kBnMeanNpy, *ntw[0]);
        dump(parity::kBnVarNpy, *ntw[1]);
        dump(parity::kBnInNpy, x);
        dump(parity::kBnOutNpy, y);
    }

    std::cout << "done\n";
    return 0;
}
