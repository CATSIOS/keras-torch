// ============================================================================
//  keras-torch : keras.hpp（总入口）
//
//  用法（和 keras-cpp 完全一致，只换 include 路径）：
//      #include <keras/keras.hpp>
//      using namespace keras;
//
//      Tensor x = imp("train-images-idx3-ubyte");
//      Sequential model;
//      model.add(Input({28,28,1}));
//      model.add(Conv2D(32, {3,3}, {1,1}, "same", "relu"));
//      ...
//      model.compile("adam", "sparse_categorical_crossentropy", {"accuracy"});
//      model.fit(x, y, 3, 128, 1, xv, yv, BestModel("best.kmodel"));
//
//  数据层（Tensor / Shape / imp / npy / datasets / StandardScaler / 初始化器）
//  直接复用 keras-cpp 的头文件（-I 指向 keras-cpp/include）；
//  网络层、优化器、训练循环、存盘则换成 LibTorch 实现。
//
//  编译要点：/std:c++20（torch 2.13 的头文件用了 C++20 语法）、/MD、/EHsc，
//  链接 torch.lib + torch_cpu.lib + c10.lib。
// ============================================================================
#pragma once

// ---- keras-cpp 的数据层（原样复用，不重写解析器）----
#include <keras/tensor.hpp>        // Tensor / Shape / random / shape_to_string
#include <keras/initializers.hpp>  // glorot_uniform 等（同一套 RNG，可复现）
#include <keras/utils.hpp>         // utils::StandardScaler / to_categorical
#include <keras/npy.hpp>           // .npy 读写
#include <keras/datasets.hpp>      // mnist / fashion_mnist
#include <keras/io.hpp>            // imp / imp_all

// ---- keras-torch 的 LibTorch 实现 ----
#include "torch_backend.hpp"
#include "activations.hpp"
#include "losses.hpp"
#include "metrics.hpp"
#include "layers.hpp"
#include "optimizers.hpp"
#include "callbacks.hpp"
#include "model.hpp"
#include "imshow.hpp"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace keras {

// Windows 控制台默认是 GBK(936)，UTF-8 输出会乱码；main 开头调一次即可。
inline void enable_utf8_console() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

// ---------------------------------------------------------------------------
// Keras 3 模块化命名空间别名（与扁平用法并存）
// ---------------------------------------------------------------------------
namespace models {
using keras::Model;
using keras::Sequential;
inline Sequential load_model(const std::string& path) { return Sequential::load(path); }
}  // namespace models

namespace layers {
using keras::Activation;
using keras::Add;
using keras::AveragePooling2D;
using keras::BatchNormalization;
using keras::Concatenate;
using keras::Conv1D;
using keras::Conv2D;
using keras::Conv2DTranspose;
using keras::Dense;
using keras::Dropout;
using keras::ELU;
using keras::Embedding;
using keras::Flatten;
using keras::GlobalAveragePooling1D;
using keras::GlobalAveragePooling2D;
using keras::GlobalMaxPooling2D;
using keras::GRU;
using keras::Input;
using keras::LayerNormalization;
using keras::LeakyReLU;
using keras::LSTM;
using keras::MaxPooling1D;
using keras::MaxPooling2D;
using keras::Reshape;
using keras::Softmax;
using keras::SpectralNormalization;
using keras::UpSampling2D;
using keras::ZeroPadding2D;
}  // namespace layers

namespace optimizers {
using keras::Adagrad;
using keras::Adam;
using keras::RMSprop;
using keras::SGD;
}  // namespace optimizers

namespace callbacks {
using keras::BestModel;
using keras::CSVLogger;
using keras::EarlyStop;
using keras::EarlyStopping;
using keras::LambdaCallback;
using keras::ModelCheckpoint;
using keras::ReduceLROnPlateau;
}  // namespace callbacks

}  // namespace keras

#define KERAS_TORCH_VERSION "0.1.0"
