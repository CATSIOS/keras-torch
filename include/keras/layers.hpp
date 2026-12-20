// ============================================================================
//  keras-torch : layers.hpp
//
//  所有层都是 torch::nn 模块的薄壳：
//    Conv2D            -> torch::nn::Conv2d + channels_last
//    Dense             -> torch::nn::Linear
//    MaxPooling2D      -> torch::max_pool2d
//    BatchNormalization-> torch 算子手写（为了和 Keras 的移动平均语义逐位一致）
//    Dropout / Flatten / Activation / GlobalAveragePooling2D / LSTM
//
//  前向/反向全交给 autograd，本文件里没有一行手写梯度。
//
//  每个层都实现这四个“可序列化”钩子：
//    type()    -> 类型名（存盘用）
//    cfg()     -> key=value 文本片段
//    params()  -> (名字, torch 张量, 是否可训练)，顺序稳定
//  于是 save/load 不需要 torch 的模块树，也不会因为版本差异读不出来。
// ============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "torch_backend.hpp"
#include "activations.hpp"

namespace keras {

// ---------------------------------------------------------------------------
// 权重正则化器（L1 / L2）
// ---------------------------------------------------------------------------
struct Regularizer {
    float l1 = 0.0f;
    float l2 = 0.0f;
    bool empty() const { return l1 == 0.0f && l2 == 0.0f; }
    torch::Tensor apply(const torch::Tensor& w) const {
        if (empty() || !w.defined()) return {};
        torch::Tensor out;
        if (l1 > 0.0f) out = l1 * w.abs().sum();
        if (l2 > 0.0f) {
            auto t = l2 * (w * w).sum();
            out = out.defined() ? (out + t) : t;
        }
        return out;
    }
};

namespace regularizers {
inline Regularizer l1(float v = 0.01f) { return {v, 0.0f}; }
inline Regularizer l2(float v = 0.01f) { return {0.0f, v}; }
inline Regularizer l1_l2(float l1_v = 0.01f, float l2_v = 0.01f) { return {l1_v, l2_v}; }
}  // namespace regularizers

// ---------------------------------------------------------------------------
// Layer 基类（公开面与 keras-cpp 的 Layer 对齐：name / trainable / built /
// input_shape / output_shape / count_params）
// ---------------------------------------------------------------------------
class Layer {
public:
    struct Param {
        std::string name;
        torch::Tensor tensor;
        bool trainable = true;
    };

    std::string name;
    bool trainable = true;
    virtual ~Layer() = default;

    virtual std::string type() const = 0;
    virtual void build(const Shape& input_shape) = 0;
    virtual void build_multi(const std::vector<Shape>& input_shapes) {
        if (input_shapes.empty()) throw std::runtime_error(type() + ": empty input shapes");
        build(input_shapes[0]);
    }
    virtual torch::Tensor forward(torch::Tensor x, bool training) = 0;
    virtual torch::Tensor forward_multi(const std::vector<torch::Tensor>& xs, bool training) {
        if (xs.size() != 1)
            throw std::runtime_error(type() + ": expected 1 input tensor, got " +
                                     std::to_string(xs.size()));
        return forward(xs[0], training);
    }
    virtual torch::Tensor regularization_loss() const { return {}; }
    virtual torch::Tensor* kernel_weight_ptr() { return nullptr; }

    virtual Shape input_shape() const { return input_shape_; }
    virtual Shape output_shape() const { return output_shape_; }
    bool built() const { return built_; }

    const Shape& declared_input_shape() const { return declared_input_shape_; }
    void set_declared_input_shape(Shape s) { declared_input_shape_ = std::move(s); }

    virtual std::vector<Param> params() const { return {}; }
    virtual std::vector<std::string> cfg() const { return {}; }

    virtual int count_params() const {
        int n = 0;
        for (const auto& p : params()) n += static_cast<int>(p.tensor.numel());
        return n;
    }
    virtual int count_trainable_params() const {
        if (!trainable) return 0;
        int n = 0;
        for (const auto& p : params())
            if (p.trainable) n += static_cast<int>(p.tensor.numel());
        return n;
    }

protected:
    bool built_ = false;
    Shape input_shape_;
    Shape output_shape_;
    Shape declared_input_shape_;
};

using LayerPtr = std::shared_ptr<Layer>;

// ---------------------------------------------------------------------------
// Functional API 符号张量与可调用层句柄（完全兼容 LayerPtr）
// ---------------------------------------------------------------------------
struct SymbolicNode;
struct SymbolicTensor {
    std::shared_ptr<SymbolicNode> node;
    Shape shape;  // 不含 batch
    bool valid() const { return static_cast<bool>(node); }
};

struct SymbolicNode {
    LayerPtr layer;
    std::vector<SymbolicTensor> inputs;
    int id = -1;
};

class LayerHandle {
public:
    LayerHandle() = default;
    LayerHandle(LayerPtr p) : ptr_(std::move(p)) {}
    template <typename T, typename = std::enable_if_t<std::is_base_of_v<Layer, T>>>
    LayerHandle(std::shared_ptr<T> p) : ptr_(std::move(p)) {}

    operator LayerPtr() const { return ptr_; }
    Layer* operator->() const { return ptr_.get(); }
    Layer& operator*() const { return *ptr_; }
    explicit operator bool() const { return static_cast<bool>(ptr_); }
    const LayerPtr& get() const { return ptr_; }

    SymbolicTensor operator()(const SymbolicTensor& x) const {
        return (*this)(std::vector<SymbolicTensor>{x});
    }
    SymbolicTensor operator()(std::initializer_list<SymbolicTensor> xs) const {
        return (*this)(std::vector<SymbolicTensor>(xs));
    }
    SymbolicTensor operator()(const std::vector<SymbolicTensor>& xs) const {
        if (!ptr_) throw std::runtime_error("Layer call on null layer");
        if (xs.empty()) throw std::runtime_error(ptr_->type() + ": expected at least 1 input");
        auto node = std::make_shared<SymbolicNode>();
        node->layer = ptr_;
        node->inputs = xs;
        Shape out_s;
        bool all_known = true;
        std::vector<Shape> in_shapes;
        in_shapes.reserve(xs.size());
        for (const auto& x : xs) {
            if (!x.valid())
                throw std::runtime_error(ptr_->type() + ": invalid SymbolicTensor input");
            if (x.shape.empty()) all_known = false;
            in_shapes.push_back(x.shape);
        }
        if (all_known) {
            if (!ptr_->built()) ptr_->build_multi(in_shapes);
            out_s = ptr_->output_shape();
        }
        return SymbolicTensor{std::move(node), std::move(out_s)};
    }

    torch::Tensor operator()(torch::Tensor x, bool training = false) const {
        return ptr_->forward(std::move(x), training);
    }

private:
    LayerPtr ptr_;
};

class InputHandle : public LayerHandle {
public:
    using LayerHandle::LayerHandle;
    InputHandle(LayerPtr p, SymbolicTensor sym) : LayerHandle(std::move(p)), sym_(std::move(sym)) {}
    operator SymbolicTensor() const { return sym_; }
    const Shape& shape() const { return sym_.shape; }

private:
    SymbolicTensor sym_;
};

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------
namespace detail {

inline std::string fmt(float v) {
    std::ostringstream os;
    os.precision(9);
    os << v;
    return os.str();
}

inline std::string fmt(int v) { return std::to_string(v); }

// "same"/"valid" 的输出尺寸与四边 padding（与 keras-cpp 的 compute_out 逐字一致）
inline void compute_out(int h, int w, int kh, int kw, int sh, int sw, const std::string& pad,
                        int& oh, int& ow, int& pt, int& pl, int& pb, int& pr) {
    if (pad == "same") {
        oh = (h + sh - 1) / sh;
        ow = (w + sw - 1) / sw;
        const int total_h = std::max((oh - 1) * sh + kh - h, 0);
        const int total_w = std::max((ow - 1) * sw + kw - w, 0);
        pt = total_h / 2;
        pl = total_w / 2;
        pb = total_h - pt;
        pr = total_w - pl;
    } else if (pad == "valid") {
        oh = (h - kh) / sh + 1;
        ow = (w - kw) / sw + 1;
        pt = pl = pb = pr = 0;
        if (h < kh || w < kw)
            throw std::runtime_error("Conv2D: kernel larger than input with padding='valid'");
    } else {
        throw std::runtime_error("padding must be 'valid' or 'same', got '" + pad + "'");
    }
}

inline Shape normalize2(const Shape& s, int fallback = 1) {
    if (s.empty()) return Shape{fallback, fallback};
    if (s.size() == 1) return Shape{s[0], s[0]};
    if (s.size() != 2) throw std::runtime_error("expected a 2-element shape, got " +
                                                shape_to_string(s));
    return s;
}

// 从内部 torch 张量（4D 为 NCHW）还原 Keras 的单样本形状（不含 batch，4D 为 HWC）
inline Shape keras_sample_shape(const torch::Tensor& x) {
    Shape s = kt::keras_shape_of(x);
    if (!s.empty()) s.erase(s.begin());
    return s;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Input：只记录形状
// ---------------------------------------------------------------------------
class InputLayer : public Layer {
public:
    explicit InputLayer(Shape shape) : shape_(std::move(shape)) {
        name = "input";
        built_ = true;
        input_shape_ = shape_;
        output_shape_ = shape_;
    }

    std::string type() const override { return "Input"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = shape_.empty() ? in : shape_;
        if (shape_.empty()) shape_ = in;
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override { return x; }

    Shape output_shape() const override { return shape_.empty() ? input_shape_ : shape_; }
    const Shape& shape() const { return shape_; }

    std::vector<std::string> cfg() const override { return {"shape=" + kt::shape_to_csv(shape_)}; }

private:
    Shape shape_;
};

// ---------------------------------------------------------------------------
// Dense：y = activation(x @ W + b)，作用在最后一维（任意 rank 都支持）
// ---------------------------------------------------------------------------
class DenseLayer : public Layer {
public:
    DenseLayer(int units, std::string activation = "linear", bool use_bias = true,
               std::string kernel_initializer = "glorot_uniform",
               std::string bias_initializer = "zeros", Regularizer kernel_regularizer = {},
               Regularizer bias_regularizer = {})
        : units_(units),
          activation_(activation.empty() ? "linear" : activation),
          use_bias_(use_bias),
          kernel_init_(std::move(kernel_initializer)),
          bias_init_(std::move(bias_initializer)),
          kernel_reg_(kernel_regularizer),
          bias_reg_(bias_regularizer) {
        name = "dense";
    }

    std::string type() const override { return "Dense"; }

    void build(const Shape& in) override {
        if (in.empty()) throw std::runtime_error("Dense: input shape cannot be empty");
        input_shape_ = in;
        const int fan_in = in.back();
        lin_ = torch::nn::Linear(torch::nn::LinearOptions(fan_in, units_).bias(use_bias_));
        // keras 的 kernel 是 (fan_in, units)，torch 的 weight 是 (units, fan_in)
        Tensor k = initialize(kernel_init_, {fan_in, units_}, fan_in, units_);
        Tensor tw({units_, fan_in});
        for (int o = 0; o < units_; ++o)
            for (int i = 0; i < fan_in; ++i) tw(o, i) = k(i, o);
        kt::assign_param(lin_->weight, tw);
        if (use_bias_) kt::assign_param(lin_->bias, initialize(bias_init_, {units_}, fan_in, units_));
        output_shape_ = in;
        output_shape_.back() = units_;
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        if (x.dim() == 4) {  // 内部是 NCHW(channels_last)，特征轴在最后 -> 先看 NHWC
            auto nhwc = x.permute({0, 2, 3, 1});
            auto y = lin_->forward(nhwc);
            auto back = y.permute({0, 3, 1, 2}).contiguous(torch::MemoryFormat::ChannelsLast);
            return kt::activate(activation_, back);
        }
        return kt::activate(activation_, lin_->forward(x));
    }

    torch::Tensor* kernel_weight_ptr() override { return lin_ ? &lin_->weight : nullptr; }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!lin_) return out;
        out.push_back({"kernel", lin_->weight, true});
        if (use_bias_) out.push_back({"bias", lin_->bias, true});
        return out;
    }

    torch::Tensor regularization_loss() const override {
        if (!lin_) return {};
        torch::Tensor r = kernel_reg_.apply(lin_->weight);
        if (use_bias_) {
            auto rb = bias_reg_.apply(lin_->bias);
            if (rb.defined()) r = r.defined() ? (r + rb) : rb;
        }
        return r;
    }

    std::vector<std::string> cfg() const override {
        return {"units=" + detail::fmt(units_), "activation=" + activation_,
                "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int units_;
    std::string activation_;
    bool use_bias_;
    std::string kernel_init_, bias_init_;
    Regularizer kernel_reg_, bias_reg_;
    torch::nn::Linear lin_{nullptr};
};

// ---------------------------------------------------------------------------
// Conv2D：NHWC 输入（内部 channels_last），padding 支持 valid / same（含不对称）
// ---------------------------------------------------------------------------
class Conv2DLayer : public Layer {
public:
    Conv2DLayer(int filters, Shape kernel_size, Shape strides = {1, 1},
                std::string padding = "valid", std::string activation = "linear",
                bool use_bias = true, std::string kernel_initializer = "glorot_uniform",
                std::string bias_initializer = "zeros", Regularizer kernel_regularizer = {},
                Regularizer bias_regularizer = {})
        : filters_(filters),
          kernel_size_(detail::normalize2(kernel_size)),
          strides_(detail::normalize2(strides)),
          padding_(padding.empty() ? "valid" : padding),
          activation_(activation.empty() ? "linear" : activation),
          use_bias_(use_bias),
          kernel_init_(std::move(kernel_initializer)),
          bias_init_(std::move(bias_initializer)),
          kernel_reg_(kernel_regularizer),
          bias_reg_(bias_regularizer) {
        name = "conv2d";
        if (padding_ != "valid" && padding_ != "same")
            throw std::runtime_error("Conv2D: padding must be 'valid' or 'same'");
    }

    std::string type() const override { return "Conv2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3) throw std::runtime_error("Conv2D expects input shape (H, W, C)");
        input_shape_ = in;
        h_ = in[0];
        w_ = in[1];
        c_ = in[2];
        kh_ = kernel_size_[0];
        kw_ = kernel_size_[1];
        sh_ = strides_[0];
        sw_ = strides_[1];
        detail::compute_out(h_, w_, kh_, kw_, sh_, sw_, padding_, oh_, ow_, pt_, pl_, pb_, pr_);

        // 上下/左右 padding 对称时直接交给 Conv2d 的 padding；不对称时自己补一次
        const bool same_sym = (pt_ == pb_) && (pl_ == pr_);
        pad_h_ = same_sym ? pt_ : 0;
        pad_w_ = same_sym ? pl_ : 0;
        manual_pad_ = !same_sym;

        conv_ = torch::nn::Conv2d(torch::nn::Conv2dOptions(c_, filters_, {kh_, kw_})
                                      .stride({sh_, sw_})
                                      .padding({pad_h_, pad_w_})
                                      .bias(use_bias_));
        const int fan_in = c_ * kh_ * kw_;
        const int fan_out = filters_ * kh_ * kw_;
        Tensor k = initialize(kernel_init_, {kh_, kw_, c_, filters_}, fan_in, fan_out);
        Tensor tw({filters_, c_, kh_, kw_});
        for (int o = 0; o < filters_; ++o)
            for (int i = 0; i < c_; ++i)
                for (int y = 0; y < kh_; ++y)
                    for (int x = 0; x < kw_; ++x) tw(o, i, y, x) = k(y, x, i, o);
        kt::assign_param(conv_->weight, tw);
        conv_->weight.set_data(
            conv_->weight.detach().contiguous(torch::MemoryFormat::ChannelsLast));
        if (use_bias_)
            kt::assign_param(conv_->bias, initialize(bias_init_, {filters_}, fan_in, fan_out));
        output_shape_ = {oh_, ow_, filters_};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        torch::Tensor in = x;
        if (manual_pad_ && (pt_ || pb_ || pl_ || pr_))
            in = torch::constant_pad_nd(x, {pl_, pr_, pt_, pb_}, 0.0);
        auto y = conv_->forward(in);
        return kt::activate(activation_, y);
    }

    torch::Tensor* kernel_weight_ptr() override { return conv_ ? &conv_->weight : nullptr; }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!conv_) return out;
        out.push_back({"kernel", conv_->weight, true});
        if (use_bias_) out.push_back({"bias", conv_->bias, true});
        return out;
    }

    torch::Tensor regularization_loss() const override {
        if (!conv_) return {};
        torch::Tensor r = kernel_reg_.apply(conv_->weight);
        if (use_bias_) {
            auto rb = bias_reg_.apply(conv_->bias);
            if (rb.defined()) r = r.defined() ? (r + rb) : rb;
        }
        return r;
    }

    std::vector<std::string> cfg() const override {
        return {"filters=" + detail::fmt(filters_),
                "kernel=" + kt::shape_to_csv(kernel_size_),
                "strides=" + kt::shape_to_csv(strides_),
                "padding=" + padding_,
                "activation=" + activation_,
                "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int filters_;
    Shape kernel_size_, strides_;
    std::string padding_, activation_;
    bool use_bias_;
    std::string kernel_init_, bias_init_;
    Regularizer kernel_reg_, bias_reg_;
    torch::nn::Conv2d conv_{nullptr};
    int h_ = 0, w_ = 0, c_ = 0, kh_ = 0, kw_ = 0, sh_ = 1, sw_ = 1;
    int oh_ = 0, ow_ = 0, pt_ = 0, pl_ = 0, pb_ = 0, pr_ = 0;
    int pad_h_ = 0, pad_w_ = 0;
    bool manual_pad_ = false;
};

// ---------------------------------------------------------------------------
// MaxPooling2D：越界当 -inf（和 keras-cpp 的“跳过越界 tap”等价）
// ---------------------------------------------------------------------------
class MaxPooling2DLayer : public Layer {
public:
    MaxPooling2DLayer(Shape pool_size = {2, 2}, Shape strides = {},
                      std::string padding = "valid")
        : pool_(detail::normalize2(pool_size)),
          strides_(strides.empty() ? pool_ : detail::normalize2(strides)),
          padding_(padding.empty() ? "valid" : padding) {
        name = "max_pooling2d";
        if (padding_ != "valid" && padding_ != "same")
            throw std::runtime_error("MaxPooling2D: padding must be 'valid' or 'same'");
    }

    std::string type() const override { return "MaxPooling2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3) throw std::runtime_error("MaxPooling2D expects input shape (H, W, C)");
        input_shape_ = in;
        detail::compute_out(in[0], in[1], pool_[0], pool_[1], strides_[0], strides_[1], padding_,
                            oh_, ow_, pt_, pl_, pb_, pr_);
        output_shape_ = {oh_, ow_, in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        torch::Tensor in = x;
        if (pt_ || pb_ || pl_ || pr_)
            in = torch::constant_pad_nd(x, {pl_, pr_, pt_, pb_},
                                        -std::numeric_limits<float>::infinity());
        return torch::max_pool2d(in, {pool_[0], pool_[1]}, {strides_[0], strides_[1]}, {0, 0});
    }

    std::vector<std::string> cfg() const override {
        return {"pool=" + kt::shape_to_csv(pool_), "strides=" + kt::shape_to_csv(strides_),
                "padding=" + padding_};
    }

private:
    Shape pool_, strides_;
    std::string padding_;
    int oh_ = 0, ow_ = 0, pt_ = 0, pl_ = 0, pb_ = 0, pr_ = 0;
};

// ---------------------------------------------------------------------------
// AveragePooling2D
// ---------------------------------------------------------------------------
class AveragePooling2DLayer : public Layer {
public:
    AveragePooling2DLayer(Shape pool_size = {2, 2}, Shape strides = {},
                          std::string padding = "valid")
        : pool_(detail::normalize2(pool_size)),
          strides_(strides.empty() ? pool_ : detail::normalize2(strides)),
          padding_(padding.empty() ? "valid" : padding) {
        name = "average_pooling2d";
    }

    std::string type() const override { return "AveragePooling2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3)
            throw std::runtime_error("AveragePooling2D expects input shape (H, W, C)");
        input_shape_ = in;
        detail::compute_out(in[0], in[1], pool_[0], pool_[1], strides_[0], strides_[1], padding_,
                            oh_, ow_, pt_, pl_, pb_, pr_);
        output_shape_ = {oh_, ow_, in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        if (pt_ == pb_ && pl_ == pr_) {
            // 对称 padding 直接交给 avg_pool2d(count_include_pad=false)，对齐 Keras 只算有效元素
            return torch::avg_pool2d(x, {pool_[0], pool_[1]}, {strides_[0], strides_[1]},
                                     {pt_, pl_}, /*ceil_mode=*/false, /*count_include_pad=*/false);
        }
        torch::Tensor in = x;
        if (pt_ || pb_ || pl_ || pr_) in = torch::constant_pad_nd(x, {pl_, pr_, pt_, pb_}, 0.0);
        return torch::avg_pool2d(in, {pool_[0], pool_[1]}, {strides_[0], strides_[1]}, {0, 0},
                                 /*ceil_mode=*/false, /*count_include_pad=*/false);
    }

    std::vector<std::string> cfg() const override {
        return {"pool=" + kt::shape_to_csv(pool_), "strides=" + kt::shape_to_csv(strides_),
                "padding=" + padding_};
    }

private:
    Shape pool_, strides_;
    std::string padding_;
    int oh_ = 0, ow_ = 0, pt_ = 0, pl_ = 0, pb_ = 0, pr_ = 0;
};

// ---------------------------------------------------------------------------
// GlobalAveragePooling2D / GlobalMaxPooling2D：(N,H,W,C) -> (N,C)
// ---------------------------------------------------------------------------
class GlobalAveragePooling2DLayer : public Layer {
public:
    GlobalAveragePooling2DLayer() { name = "global_average_pooling2d"; }
    std::string type() const override { return "GlobalAveragePooling2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3)
            throw std::runtime_error("GlobalAveragePooling2D expects input shape (H, W, C)");
        input_shape_ = in;
        output_shape_ = {in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        return x.mean({2, 3}, /*keepdim=*/false);
    }

    std::vector<std::string> cfg() const override { return {}; }
};

class GlobalMaxPooling2DLayer : public Layer {
public:
    GlobalMaxPooling2DLayer() { name = "global_max_pooling2d"; }
    std::string type() const override { return "GlobalMaxPooling2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3)
            throw std::runtime_error("GlobalMaxPooling2D expects input shape (H, W, C)");
        input_shape_ = in;
        output_shape_ = {in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto flat = x.reshape({x.size(0), x.size(1), x.size(2) * x.size(3)});
        return std::get<0>(flat.max(2));
    }

    std::vector<std::string> cfg() const override { return {}; }
};

// ---------------------------------------------------------------------------
// Flatten：(N,H,W,C) -> (N, H*W*C)，顺序与 keras-cpp 的 NHWC 压平完全一致
// ---------------------------------------------------------------------------
class FlattenLayer : public Layer {
public:
    FlattenLayer() { name = "flatten"; }
    std::string type() const override { return "Flatten"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        int n = 1;
        for (int d : in) n *= d;
        output_shape_ = {n};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        const int64_t n = x.size(0);
        if (x.dim() == 4) {
            // channels_last -> NHWC 是连续内存，permute 之后 reshape 就是纯 view
            auto nhwc = x.permute({0, 2, 3, 1}).contiguous();
            return nhwc.reshape({n, -1});
        }
        return x.contiguous().reshape({n, -1});
    }

    std::vector<std::string> cfg() const override { return {}; }
};

// ---------------------------------------------------------------------------
// Dropout
// ---------------------------------------------------------------------------
class DropoutLayer : public Layer {
public:
    explicit DropoutLayer(float rate) : rate_(rate) {
        name = "dropout";
        if (rate_ < 0.0f || rate_ >= 1.0f) throw std::runtime_error("Dropout: rate in [0, 1)");
    }
    std::string type() const override { return "Dropout"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool training) override {
        if (!training || rate_ == 0.0f) return x;
        return torch::dropout(x, static_cast<double>(rate_), true);
    }

    std::vector<std::string> cfg() const override { return {"rate=" + detail::fmt(rate_)}; }

private:
    float rate_;
};

// ---------------------------------------------------------------------------
// BatchNormalization
//
//  与 Keras / keras-cpp 的语义逐条对齐：
//    训练：用当前 batch 的均值/方差（**有偏**，除以 N），
//          moving = momentum*moving + (1-momentum)*batch
//    推理：用 moving_mean / moving_var
//    y = gamma * (x - mean) / sqrt(var + eps) + beta
//  torch::nn::BatchNorm* 的 running_var 用无偏估计，和 Keras 有 1/N 的差异，
//  所以这里用算子手写（梯度仍然由 autograd 自动求）。
// ---------------------------------------------------------------------------
class BatchNormalizationLayer : public Layer {
public:
    BatchNormalizationLayer(float momentum = 0.99f, float epsilon = 1e-3f, bool center = true,
                            bool scale = true)
        : momentum_(momentum), epsilon_(epsilon), center_(center), scale_(scale) {
        name = "batch_normalization";
    }
    std::string type() const override { return "BatchNormalization"; }

    void build(const Shape& in) override {
        if (in.empty()) throw std::runtime_error("BatchNormalization: empty input shape");
        input_shape_ = in;
        output_shape_ = in;
        const int64_t c = in.back();
        auto opts = kt::f32();
        gamma_ = torch::ones({c}, opts).set_requires_grad(scale_);
        beta_ = torch::zeros({c}, opts).set_requires_grad(center_);
        moving_mean_ = torch::zeros({c}, opts);
        moving_var_ = torch::ones({c}, opts);
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool training) override {
        if (!built_) build(detail::keras_sample_shape(x));
        const int64_t rank = x.dim();
        auto w = scale_ ? gamma_ : torch::Tensor();
        auto b = center_ ? beta_ : torch::Tensor();

        // 2D (N, C) 和 4D (N, C, H, W) 直接走融合 oneDNN batch_norm 内核
        if (rank == 2 || rank == 4) {
            if (training) {
                auto [out, save_mean, save_invstd] = torch::native_batch_norm(
                    x, w, b, torch::Tensor(), torch::Tensor(),
                    /*training=*/true, /*momentum=*/0.0, static_cast<double>(epsilon_));
                {
                    torch::NoGradGuard ng;
                    auto var_biased =
                        (1.0f / (save_invstd * save_invstd) - epsilon_).clamp_min(0.0f);
                    moving_mean_.mul_(momentum_).add_(save_mean, 1.0 - momentum_);
                    moving_var_.mul_(momentum_).add_(var_biased, 1.0 - momentum_);
                }
                return out;
            }
            return torch::batch_norm(x, w, b, moving_mean_, moving_var_,
                                     /*training=*/false, /*momentum=*/0.0,
                                     static_cast<double>(epsilon_), /*cudnn_enabled=*/false);
        }

        // 3D 等其它 rank：特征轴在最后一维，保留通用路径
        const int64_t c = x.size(rank - 1);
        std::vector<int64_t> dims;
        for (int64_t d = 0; d + 1 < rank; ++d) dims.push_back(d);
        std::vector<int64_t> bshape(static_cast<size_t>(rank), 1);
        bshape[rank - 1] = c;
        auto gamma = gamma_.reshape(bshape);
        auto beta = beta_.reshape(bshape);

        torch::Tensor mean, var;
        if (training) {
            mean = x.mean(dims, /*keepdim=*/true);
            auto centered = x - mean;
            var = (centered * centered).mean(dims, /*keepdim=*/true);
            {
                torch::NoGradGuard ng;
                auto m = mean.detach().reshape({c});
                auto v = var.detach().reshape({c});
                moving_mean_.mul_(momentum_).add_(m, 1.0 - momentum_);
                moving_var_.mul_(momentum_).add_(v, 1.0 - momentum_);
            }
        } else {
            mean = moving_mean_.reshape(bshape);
            var = moving_var_.reshape(bshape);
        }

        auto xhat = (x - mean) * torch::rsqrt(var + epsilon_);
        auto out = scale_ ? (xhat * gamma) : xhat;
        return center_ ? (out + beta) : out;
    }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!built_) return out;
        if (scale_) out.push_back({"gamma", gamma_, true});
        if (center_) out.push_back({"beta", beta_, true});
        out.push_back({"moving_mean", moving_mean_, false});
        out.push_back({"moving_var", moving_var_, false});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"momentum=" + detail::fmt(momentum_), "epsilon=" + detail::fmt(epsilon_),
                "center=" + std::string(center_ ? "1" : "0"),
                "scale=" + std::string(scale_ ? "1" : "0")};
    }

private:
    float momentum_, epsilon_;
    bool center_, scale_;
    torch::Tensor gamma_, beta_, moving_mean_, moving_var_;
};

// ---------------------------------------------------------------------------
// Activation
// ---------------------------------------------------------------------------
class ActivationLayer : public Layer {
public:
    explicit ActivationLayer(std::string activation) : activation_(std::move(activation)) {
        name = "activation";
    }
    std::string type() const override { return "Activation"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        return kt::activate(activation_, x);
    }

    std::vector<std::string> cfg() const override { return {"activation=" + activation_}; }

private:
    std::string activation_;
};

// ---------------------------------------------------------------------------
// Reshape（目标形状不含 batch）
// ---------------------------------------------------------------------------
class ReshapeLayer : public Layer {
public:
    explicit ReshapeLayer(Shape target) : target_(std::move(target)) { name = "reshape"; }
    std::string type() const override { return "Reshape"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        int in_numel = 1;
        for (int d : in) in_numel *= d;
        output_shape_ = target_;
        int neg_idx = -1;
        int known = 1;
        for (size_t i = 0; i < output_shape_.size(); ++i) {
            if (output_shape_[i] == -1) {
                if (neg_idx >= 0) throw std::runtime_error("Reshape: at most one dimension may be -1");
                neg_idx = static_cast<int>(i);
            } else {
                known *= output_shape_[i];
            }
        }
        if (neg_idx >= 0) {
            if (known <= 0 || in_numel % known != 0)
                throw std::runtime_error("Reshape: cannot infer -1 dimension for input " +
                                         shape_to_string(in));
            output_shape_[static_cast<size_t>(neg_idx)] = in_numel / known;
        }
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        const int64_t n = x.size(0);
        // 先统一回 Keras 内存顺序（4D 内部是 NCHW channels_last -> 转回 NHWC 连续）
        torch::Tensor src =
            (x.dim() == 4) ? x.permute({0, 2, 3, 1}).contiguous() : x.contiguous();
        const Shape& out_s = output_shape_.empty() ? target_ : output_shape_;
        if (out_s.size() == 3) {
            // 目标为 Keras (H, W, C) -> 内部统一为 (N, C, H, W) channels_last
            auto nhwc = src.reshape({n, out_s[0], out_s[1], out_s[2]});
            return nhwc.permute({0, 3, 1, 2}).contiguous(torch::MemoryFormat::ChannelsLast);
        }
        std::vector<int64_t> s{n};
        for (int d : out_s) s.push_back(d);
        return src.reshape(s);
    }

    std::vector<std::string> cfg() const override { return {"shape=" + kt::shape_to_csv(target_)}; }

private:
    Shape target_;
};

// ---------------------------------------------------------------------------
// LeakyReLU / ELU / Softmax（keras-cpp 也有，方便迁移）
// ---------------------------------------------------------------------------
class LeakyReLULayer : public Layer {
public:
    explicit LeakyReLULayer(float alpha = 0.3f) : alpha_(alpha) { name = "leaky_re_lu"; }
    std::string type() const override { return "LeakyReLU"; }
    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }
    torch::Tensor forward(torch::Tensor x, bool) override { return torch::leaky_relu(x, alpha_); }
    std::vector<std::string> cfg() const override { return {"alpha=" + detail::fmt(alpha_)}; }

private:
    float alpha_;
};

class ELULayer : public Layer {
public:
    explicit ELULayer(float alpha = 1.0f) : alpha_(alpha) { name = "elu"; }
    std::string type() const override { return "ELU"; }
    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }
    torch::Tensor forward(torch::Tensor x, bool) override { return torch::elu(x, alpha_); }
    std::vector<std::string> cfg() const override { return {"alpha=" + detail::fmt(alpha_)}; }

private:
    float alpha_;
};

class SoftmaxLayer : public Layer {
public:
    SoftmaxLayer() { name = "softmax"; }
    std::string type() const override { return "Softmax"; }
    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }
    torch::Tensor forward(torch::Tensor x, bool) override {
        return torch::softmax(x, kt::channel_dim(x));
    }
    std::vector<std::string> cfg() const override { return {}; }
};

// ---------------------------------------------------------------------------
// LSTM：(N,T,F) -> (N,Units) 或 (N,T,Units)
//
//  用 torch::nn::LSTM（batch_first=true）实现。注意：
//    * 内部张量约定里 3 维就是 (N,T,F)，和 torch 的 batch_first 一致，不用转置；
//    * 门顺序 i,f,g,o 与 Keras 相同；激活固定 tanh/sigmoid（torch 的实现），
//      所以 activation/recurrent_activation 参数只做签名兼容，不改变数值路径。
// ---------------------------------------------------------------------------
class LSTMLayer : public Layer {
public:
    LSTMLayer(int units, std::string activation = "tanh",
              std::string recurrent_activation = "sigmoid", bool return_sequences = false,
              bool use_bias = true)
        : units_(units),
          activation_(std::move(activation)),
          recurrent_activation_(std::move(recurrent_activation)),
          return_sequences_(return_sequences),
          use_bias_(use_bias) {
        name = "lstm";
    }
    std::string type() const override { return "LSTM"; }

    void build(const Shape& in) override {
        if (in.size() != 2) throw std::runtime_error("LSTM expects input shape (T, F)");
        input_shape_ = in;
        lstm_ = torch::nn::LSTM(torch::nn::LSTMOptions(in[1], units_)
                                    .batch_first(true)
                                    .bias(use_bias_));
        output_shape_ = return_sequences_ ? Shape{in[0], units_} : Shape{units_};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto out = lstm_->forward(x);
        auto seq = std::get<0>(out);  // (N, T, Units)
        if (return_sequences_) return seq;
        return seq.select(1, seq.size(1) - 1);  // 最后一步
    }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!lstm_) return out;
        // torch 的 RNN 参数名带 "weight_ih_l0" 这类后缀，且不同版本暴露方式不同，
        // 这里按注册顺序统一编号，save/load 两边一致即可。
        int i = 0;
        for (const auto& t : lstm_->parameters())
            out.push_back({"p" + std::to_string(i++), t, true});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"units=" + detail::fmt(units_), "activation=" + activation_,
                "recurrent_activation=" + recurrent_activation_,
                "return_sequences=" + std::string(return_sequences_ ? "1" : "0"),
                "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int units_;
    std::string activation_, recurrent_activation_;
    bool return_sequences_, use_bias_;
    torch::nn::LSTM lstm_{nullptr};
};

// ---------------------------------------------------------------------------
// Conv2DTranspose（反卷积，DCGAN / 分割核心层）
// ---------------------------------------------------------------------------
class Conv2DTransposeLayer : public Layer {
public:
    Conv2DTransposeLayer(int filters, Shape kernel_size, Shape strides = {1, 1},
                         std::string padding = "valid", std::string activation = "linear",
                         bool use_bias = true, std::string kernel_initializer = "glorot_uniform",
                         std::string bias_initializer = "zeros",
                         Regularizer kernel_regularizer = {}, Regularizer bias_regularizer = {})
        : filters_(filters),
          kernel_size_(detail::normalize2(kernel_size)),
          strides_(detail::normalize2(strides)),
          padding_(padding.empty() ? "valid" : padding),
          activation_(activation.empty() ? "linear" : activation),
          use_bias_(use_bias),
          kernel_init_(std::move(kernel_initializer)),
          bias_init_(std::move(bias_initializer)),
          kernel_reg_(kernel_regularizer),
          bias_reg_(bias_regularizer) {
        name = "conv2d_transpose";
        if (padding_ != "valid" && padding_ != "same")
            throw std::runtime_error("Conv2DTranspose: padding must be 'valid' or 'same'");
    }

    std::string type() const override { return "Conv2DTranspose"; }

    void build(const Shape& in) override {
        if (in.size() != 3)
            throw std::runtime_error("Conv2DTranspose expects input shape (H, W, C)");
        input_shape_ = in;
        const int h = in[0], w = in[1], c = in[2];
        const int kh = kernel_size_[0], kw = kernel_size_[1];
        const int sh = strides_[0], sw = strides_[1];
        int oh = 0, ow = 0, pad_h = 0, pad_w = 0, out_pad_h = 0, out_pad_w = 0;
        if (padding_ == "valid") {
            oh = (h - 1) * sh + kh;
            ow = (w - 1) * sw + kw;
        } else {
            oh = h * sh;
            ow = w * sw;
            const int total_h = std::max((h - 1) * sh + kh - oh, 0);
            const int total_w = std::max((w - 1) * sw + kw - ow, 0);
            pad_h = (total_h + 1) / 2;
            pad_w = (total_w + 1) / 2;
            out_pad_h = 2 * pad_h - total_h;
            out_pad_w = 2 * pad_w - total_w;
        }
        deconv_ = torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(c, filters_, {kh, kw})
                .stride({sh, sw})
                .padding({pad_h, pad_w})
                .output_padding({out_pad_h, out_pad_w})
                .bias(use_bias_));
        const int fan_in = c * kh * kw;
        const int fan_out = filters_ * kh * kw;
        Tensor k = initialize(kernel_init_, {kh, kw, filters_, c}, fan_in, fan_out);
        Tensor tw({c, filters_, kh, kw});
        for (int i = 0; i < c; ++i)
            for (int o = 0; o < filters_; ++o)
                for (int y = 0; y < kh; ++y)
                    for (int x = 0; x < kw; ++x) tw(i, o, y, x) = k(y, x, o, i);
        kt::assign_param(deconv_->weight, tw);
        if (use_bias_)
            kt::assign_param(deconv_->bias, initialize(bias_init_, {filters_}, fan_in, fan_out));
        output_shape_ = {oh, ow, filters_};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto y = deconv_->forward(x);
        if (!y.is_contiguous(torch::MemoryFormat::ChannelsLast))
            y = y.contiguous(torch::MemoryFormat::ChannelsLast);
        return kt::activate(activation_, y);
    }

    torch::Tensor regularization_loss() const override {
        if (!deconv_) return {};
        torch::Tensor r = kernel_reg_.apply(deconv_->weight);
        if (use_bias_) {
            auto rb = bias_reg_.apply(deconv_->bias);
            if (rb.defined()) r = r.defined() ? (r + rb) : rb;
        }
        return r;
    }

    torch::Tensor* kernel_weight_ptr() override { return deconv_ ? &deconv_->weight : nullptr; }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!deconv_) return out;
        out.push_back({"kernel", deconv_->weight, true});
        if (use_bias_) out.push_back({"bias", deconv_->bias, true});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"filters=" + detail::fmt(filters_),
                "kernel=" + kt::shape_to_csv(kernel_size_),
                "strides=" + kt::shape_to_csv(strides_),
                "padding=" + padding_,
                "activation=" + activation_,
                "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int filters_;
    Shape kernel_size_, strides_;
    std::string padding_, activation_;
    bool use_bias_;
    std::string kernel_init_, bias_init_;
    Regularizer kernel_reg_, bias_reg_;
    torch::nn::ConvTranspose2d deconv_{nullptr};
};

// ---------------------------------------------------------------------------
// UpSampling2D / ZeroPadding2D
// ---------------------------------------------------------------------------
class UpSampling2DLayer : public Layer {
public:
    explicit UpSampling2DLayer(Shape size = {2, 2}, std::string interpolation = "nearest")
        : size_(detail::normalize2(size, 2)),
          interp_(interpolation.empty() ? "nearest" : std::move(interpolation)) {
        name = "up_sampling2d";
        if (interp_ != "nearest" && interp_ != "bilinear")
            throw std::runtime_error("UpSampling2D: interpolation must be 'nearest' or 'bilinear'");
    }
    std::string type() const override { return "UpSampling2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3) throw std::runtime_error("UpSampling2D expects input shape (H, W, C)");
        input_shape_ = in;
        output_shape_ = {in[0] * size_[0], in[1] * size_[1], in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        const int64_t oh = x.size(2) * size_[0];
        const int64_t ow = x.size(3) * size_[1];
        torch::Tensor y = (interp_ == "bilinear")
                              ? torch::upsample_bilinear2d(x, {oh, ow}, /*align_corners=*/false)
                              : torch::upsample_nearest2d(x, {oh, ow});
        if (!y.is_contiguous(torch::MemoryFormat::ChannelsLast))
            y = y.contiguous(torch::MemoryFormat::ChannelsLast);
        return y;
    }

    std::vector<std::string> cfg() const override {
        return {"size=" + kt::shape_to_csv(size_), "interpolation=" + interp_};
    }

private:
    Shape size_;
    std::string interp_;
};

class ZeroPadding2DLayer : public Layer {
public:
    explicit ZeroPadding2DLayer(Shape pad = {1, 1}) : pad_(normalize_pad4(std::move(pad))) {
        name = "zero_padding2d";
    }
    std::string type() const override { return "ZeroPadding2D"; }

    void build(const Shape& in) override {
        if (in.size() != 3) throw std::runtime_error("ZeroPadding2D expects input shape (H, W, C)");
        input_shape_ = in;
        output_shape_ = {in[0] + pad_[0] + pad_[1], in[1] + pad_[2] + pad_[3], in[2]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto y = torch::constant_pad_nd(x, {pad_[2], pad_[3], pad_[0], pad_[1]}, 0.0);
        if (!y.is_contiguous(torch::MemoryFormat::ChannelsLast))
            y = y.contiguous(torch::MemoryFormat::ChannelsLast);
        return y;
    }

    std::vector<std::string> cfg() const override { return {"padding=" + kt::shape_to_csv(pad_)}; }

private:
    static Shape normalize_pad4(const Shape& p) {
        if (p.size() == 1) return {p[0], p[0], p[0], p[0]};
        if (p.size() == 2) return {p[0], p[0], p[1], p[1]};
        if (p.size() == 4) return p;
        throw std::runtime_error("ZeroPadding2D: expected 1, 2, or 4 integers");
    }
    Shape pad_;  // top, bottom, left, right
};

// ---------------------------------------------------------------------------
// Merge 层：Add / Concatenate（Functional API 残差/U-Net 用）
// ---------------------------------------------------------------------------
class AddLayer : public Layer {
public:
    AddLayer() { name = "add"; }
    std::string type() const override { return "Add"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }
    void build_multi(const std::vector<Shape>& ins) override {
        if (ins.empty()) throw std::runtime_error("Add: empty inputs");
        for (size_t i = 1; i < ins.size(); ++i)
            if (ins[i] != ins[0])
                throw std::runtime_error("Add: shape mismatch " + shape_to_string(ins[0]) +
                                         " vs " + shape_to_string(ins[i]));
        build(ins[0]);
    }

    torch::Tensor forward(torch::Tensor x, bool) override { return x; }
    torch::Tensor forward_multi(const std::vector<torch::Tensor>& xs, bool) override {
        if (xs.empty()) throw std::runtime_error("Add: empty inputs");
        torch::Tensor out = xs[0];
        for (size_t i = 1; i < xs.size(); ++i) out = out + xs[i];
        return out;
    }
};

class ConcatenateLayer : public Layer {
public:
    explicit ConcatenateLayer(int axis = -1) : axis_(axis) { name = "concatenate"; }
    std::string type() const override { return "Concatenate"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        output_shape_ = in;
        built_ = true;
    }
    void build_multi(const std::vector<Shape>& ins) override {
        if (ins.empty()) throw std::runtime_error("Concatenate: empty inputs");
        const int rank = static_cast<int>(ins[0].size());
        const int ax = axis_ < 0 ? (rank + axis_) : (axis_ - 1);  // axis_ 含 batch
        if (ax < 0 || ax >= rank)
            throw std::runtime_error("Concatenate: invalid axis " + std::to_string(axis_));
        Shape out = ins[0];
        for (size_t i = 1; i < ins.size(); ++i) {
            if (static_cast<int>(ins[i].size()) != rank)
                throw std::runtime_error("Concatenate: rank mismatch");
            for (int d = 0; d < rank; ++d) {
                if (d == ax) out[static_cast<size_t>(d)] += ins[i][static_cast<size_t>(d)];
                else if (ins[i][static_cast<size_t>(d)] != out[static_cast<size_t>(d)])
                    throw std::runtime_error("Concatenate: dimension mismatch");
            }
        }
        input_shape_ = ins[0];
        output_shape_ = std::move(out);
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override { return x; }
    torch::Tensor forward_multi(const std::vector<torch::Tensor>& xs, bool) override {
        if (xs.empty()) throw std::runtime_error("Concatenate: empty inputs");
        int64_t dim = axis_;
        if (xs[0].dim() == 4 && (axis_ == -1 || axis_ == 3)) dim = 1;  // channels_last 特征轴
        else if (dim < 0) dim = xs[0].dim() + dim;
        auto out = torch::cat(xs, dim);
        if (out.dim() == 4 && !out.is_contiguous(torch::MemoryFormat::ChannelsLast))
            out = out.contiguous(torch::MemoryFormat::ChannelsLast);
        return out;
    }

    std::vector<std::string> cfg() const override { return {"axis=" + detail::fmt(axis_)}; }

private:
    int axis_;
};

// ---------------------------------------------------------------------------
// Embedding / LayerNormalization / GRU / Conv1D / MaxPooling1D / GlobalAveragePooling1D
// ---------------------------------------------------------------------------
class EmbeddingLayer : public Layer {
public:
    EmbeddingLayer(int input_dim, int output_dim) : input_dim_(input_dim), output_dim_(output_dim) {
        name = "embedding";
    }
    std::string type() const override { return "Embedding"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        emb_ = torch::nn::Embedding(torch::nn::EmbeddingOptions(input_dim_, output_dim_));
        output_shape_ = in;
        output_shape_.push_back(output_dim_);
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        return emb_->forward(x.to(torch::kLong));
    }

    torch::Tensor* kernel_weight_ptr() override { return emb_ ? &emb_->weight : nullptr; }

    std::vector<Param> params() const override {
        if (!emb_) return {};
        return {{"embeddings", emb_->weight, true}};
    }

    std::vector<std::string> cfg() const override {
        return {"input_dim=" + detail::fmt(input_dim_), "output_dim=" + detail::fmt(output_dim_)};
    }

private:
    int input_dim_, output_dim_;
    torch::nn::Embedding emb_{nullptr};
};

class LayerNormalizationLayer : public Layer {
public:
    LayerNormalizationLayer(float epsilon = 1e-3f, bool center = true, bool scale = true)
        : epsilon_(epsilon), center_(center), scale_(scale) {
        name = "layer_normalization";
    }
    std::string type() const override { return "LayerNormalization"; }

    void build(const Shape& in) override {
        if (in.empty()) throw std::runtime_error("LayerNormalization: empty input shape");
        input_shape_ = in;
        output_shape_ = in;
        const int64_t c = in.back();
        auto opts = kt::f32();
        gamma_ = torch::ones({c}, opts).set_requires_grad(scale_);
        beta_ = torch::zeros({c}, opts).set_requires_grad(center_);
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        const int64_t c = gamma_.size(0);
        auto w = scale_ ? gamma_ : torch::Tensor();
        auto b = center_ ? beta_ : torch::Tensor();
        if (x.dim() == 4) {
            auto nhwc = x.permute({0, 2, 3, 1});
            auto y = torch::layer_norm(nhwc, {c}, w, b, static_cast<double>(epsilon_));
            return y.permute({0, 3, 1, 2}).contiguous(torch::MemoryFormat::ChannelsLast);
        }
        return torch::layer_norm(x, {c}, w, b, static_cast<double>(epsilon_));
    }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!built_) return out;
        if (scale_) out.push_back({"gamma", gamma_, true});
        if (center_) out.push_back({"beta", beta_, true});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"epsilon=" + detail::fmt(epsilon_),
                "center=" + std::string(center_ ? "1" : "0"),
                "scale=" + std::string(scale_ ? "1" : "0")};
    }

private:
    float epsilon_;
    bool center_, scale_;
    torch::Tensor gamma_, beta_;
};

class GRULayer : public Layer {
public:
    GRULayer(int units, bool return_sequences = false, bool use_bias = true)
        : units_(units), return_sequences_(return_sequences), use_bias_(use_bias) {
        name = "gru";
    }
    std::string type() const override { return "GRU"; }

    void build(const Shape& in) override {
        if (in.size() != 2) throw std::runtime_error("GRU expects input shape (T, F)");
        input_shape_ = in;
        gru_ = torch::nn::GRU(
            torch::nn::GRUOptions(in[1], units_).batch_first(true).bias(use_bias_));
        output_shape_ = return_sequences_ ? Shape{in[0], units_} : Shape{units_};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto seq = std::get<0>(gru_->forward(x));
        if (return_sequences_) return seq;
        return seq.select(1, seq.size(1) - 1);
    }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!gru_) return out;
        int i = 0;
        for (const auto& t : gru_->parameters()) out.push_back({"p" + std::to_string(i++), t, true});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"units=" + detail::fmt(units_),
                "return_sequences=" + std::string(return_sequences_ ? "1" : "0"),
                "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int units_;
    bool return_sequences_, use_bias_;
    torch::nn::GRU gru_{nullptr};
};

class Conv1DLayer : public Layer {
public:
    Conv1DLayer(int filters, int kernel_size, int strides = 1, std::string padding = "valid",
                std::string activation = "linear", bool use_bias = true)
        : filters_(filters),
          kernel_size_(kernel_size),
          strides_(strides),
          padding_(padding.empty() ? "valid" : std::move(padding)),
          activation_(activation.empty() ? "linear" : std::move(activation)),
          use_bias_(use_bias) {
        name = "conv1d";
        if (padding_ != "valid" && padding_ != "same")
            throw std::runtime_error("Conv1D: padding must be 'valid' or 'same'");
    }
    std::string type() const override { return "Conv1D"; }

    void build(const Shape& in) override {
        if (in.size() != 2) throw std::runtime_error("Conv1D expects input shape (T, C)");
        input_shape_ = in;
        const int t = in[0], c = in[1];
        int ot = 0;
        if (padding_ == "same") {
            ot = (t + strides_ - 1) / strides_;
            const int total = std::max((ot - 1) * strides_ + kernel_size_ - t, 0);
            pl_ = total / 2;
            pr_ = total - pl_;
        } else {
            if (t < kernel_size_)
                throw std::runtime_error("Conv1D: kernel larger than input with padding='valid'");
            ot = (t - kernel_size_) / strides_ + 1;
            pl_ = pr_ = 0;
        }
        const int pad = (pl_ == pr_) ? pl_ : 0;
        manual_pad_ = (pl_ != pr_);
        conv_ = torch::nn::Conv1d(torch::nn::Conv1dOptions(c, filters_, kernel_size_)
                                      .stride(strides_)
                                      .padding(pad)
                                      .bias(use_bias_));
        output_shape_ = {ot, filters_};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto nct = x.transpose(1, 2);
        if (manual_pad_ && (pl_ || pr_)) nct = torch::constant_pad_nd(nct, {pl_, pr_}, 0.0);
        auto y = conv_->forward(nct).transpose(1, 2);
        return kt::activate(activation_, y);
    }

    torch::Tensor* kernel_weight_ptr() override { return conv_ ? &conv_->weight : nullptr; }

    std::vector<Param> params() const override {
        std::vector<Param> out;
        if (!conv_) return out;
        out.push_back({"kernel", conv_->weight, true});
        if (use_bias_) out.push_back({"bias", conv_->bias, true});
        return out;
    }

    std::vector<std::string> cfg() const override {
        return {"filters=" + detail::fmt(filters_), "kernel=" + detail::fmt(kernel_size_),
                "strides=" + detail::fmt(strides_),  "padding=" + padding_,
                "activation=" + activation_,         "use_bias=" + std::string(use_bias_ ? "1" : "0")};
    }

private:
    int filters_, kernel_size_, strides_;
    std::string padding_, activation_;
    bool use_bias_;
    int pl_ = 0, pr_ = 0;
    bool manual_pad_ = false;
    torch::nn::Conv1d conv_{nullptr};
};

class MaxPooling1DLayer : public Layer {
public:
    explicit MaxPooling1DLayer(int pool_size = 2, int strides = 0, std::string padding = "valid")
        : pool_(pool_size),
          strides_(strides > 0 ? strides : pool_size),
          padding_(padding.empty() ? "valid" : std::move(padding)) {
        name = "max_pooling1d";
    }
    std::string type() const override { return "MaxPooling1D"; }

    void build(const Shape& in) override {
        if (in.size() != 2) throw std::runtime_error("MaxPooling1D expects input shape (T, C)");
        input_shape_ = in;
        const int t = in[0];
        int ot = 0;
        if (padding_ == "same") {
            ot = (t + strides_ - 1) / strides_;
            const int total = std::max((ot - 1) * strides_ + pool_ - t, 0);
            pl_ = total / 2;
            pr_ = total - pl_;
        } else {
            ot = (t - pool_) / strides_ + 1;
            pl_ = pr_ = 0;
        }
        output_shape_ = {ot, in[1]};
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        auto nct = x.transpose(1, 2);
        if (pl_ || pr_)
            nct = torch::constant_pad_nd(nct, {pl_, pr_}, -std::numeric_limits<float>::infinity());
        return torch::max_pool1d(nct, pool_, strides_, 0).transpose(1, 2);
    }

    std::vector<std::string> cfg() const override {
        return {"pool=" + detail::fmt(pool_), "strides=" + detail::fmt(strides_),
                "padding=" + padding_};
    }

private:
    int pool_, strides_;
    std::string padding_;
    int pl_ = 0, pr_ = 0;
};

class GlobalAveragePooling1DLayer : public Layer {
public:
    GlobalAveragePooling1DLayer() { name = "global_average_pooling1d"; }
    std::string type() const override { return "GlobalAveragePooling1D"; }
    void build(const Shape& in) override {
        if (in.size() != 2)
            throw std::runtime_error("GlobalAveragePooling1D expects input shape (T, C)");
        input_shape_ = in;
        output_shape_ = {in[1]};
        built_ = true;
    }
    torch::Tensor forward(torch::Tensor x, bool) override {
        if (!built_) build(detail::keras_sample_shape(x));
        return x.mean(1, /*keepdim=*/false);
    }
};

// ===========================================================================
//  C++20 指定初始化器 Options 结构体 & 工厂函数（兼容位置参数 + 关键字参数风格）
// ===========================================================================
struct ShapeOrInt {
    Shape value;
    ShapeOrInt(int v) : value{v, v} {}
    ShapeOrInt(Shape s) : value(std::move(s)) {}
    ShapeOrInt(std::initializer_list<int> s) : value(s) {}
    operator const Shape&() const { return value; }
};

struct InputOptions {
    Shape shape;
    std::string name;
};

struct DenseOptions {
    std::string activation = "linear";
    bool use_bias = true;
    std::string kernel_initializer = "glorot_uniform";
    std::string bias_initializer = "zeros";
    Regularizer kernel_regularizer = {};
    Regularizer bias_regularizer = {};
    Shape input_shape = {};
};

struct Conv2DOptions {
    ShapeOrInt strides = Shape{1, 1};
    std::string padding = "valid";
    std::string activation = "linear";
    bool use_bias = true;
    std::string kernel_initializer = "glorot_uniform";
    std::string bias_initializer = "zeros";
    Regularizer kernel_regularizer = {};
    Regularizer bias_regularizer = {};
    Shape input_shape = {};
};

struct Conv2DTransposeOptions {
    ShapeOrInt strides = Shape{1, 1};
    std::string padding = "valid";
    std::string activation = "linear";
    bool use_bias = true;
    std::string kernel_initializer = "glorot_uniform";
    std::string bias_initializer = "zeros";
    Regularizer kernel_regularizer = {};
    Regularizer bias_regularizer = {};
    Shape input_shape = {};
};

struct Pooling2DOptions {
    ShapeOrInt pool_size = Shape{2, 2};
    Shape strides = {};
    std::string padding = "valid";
};

struct BatchNormalizationOptions {
    float momentum = 0.99f;
    float epsilon = 1e-3f;
    bool center = true;
    bool scale = true;
    Shape input_shape = {};
};

struct DropoutOptions {
    float rate = 0.5f;
};

struct LSTMOptions {
    std::string activation = "tanh";
    std::string recurrent_activation = "sigmoid";
    bool return_sequences = false;
    bool use_bias = true;
    Shape input_shape = {};
};

struct GRUOptions {
    bool return_sequences = false;
    bool use_bias = true;
    Shape input_shape = {};
};

struct UpSampling2DOptions {
    ShapeOrInt size = Shape{2, 2};
    std::string interpolation = "nearest";
};

struct EmbeddingOptions {
    int input_dim = 0;
    int output_dim = 0;
    Shape input_shape = {};
};

struct LayerNormalizationOptions {
    float epsilon = 1e-3f;
    bool center = true;
    bool scale = true;
    Shape input_shape = {};
};

struct Conv1DOptions {
    int strides = 1;
    std::string padding = "valid";
    std::string activation = "linear";
    bool use_bias = true;
    Shape input_shape = {};
};

struct SpectralNormalizationOptions {
    int power_iterations = 1;
    float eps = 1e-12f;
};

// ---------------------------------------------------------------------------
// SpectralNormalization（谱归一化包装层，与 Keras 3 用法一致）：
//   SpectralNormalization(Conv2D(64, 5, {.strides = 2, .padding = "same"}))
//   SpectralNormalization(Dense(1), {.power_iterations = 1})
//
//   前向通过幂迭代估计权重的谱范数（最大奇异值 σ），用 W / σ 参与前向计算，
//   梯度经 autograd 精确回传到原始叶子权重 W，原权重本身不被原地覆盖。
// ---------------------------------------------------------------------------
class SpectralNormalizationLayer : public Layer {
public:
    SpectralNormalizationLayer(LayerPtr inner, int power_iterations = 1, float eps = 1e-12f)
        : inner_(std::move(inner)), power_iterations_(power_iterations), eps_(eps) {
        if (!inner_) throw std::runtime_error("SpectralNormalization: inner layer is null");
        if (power_iterations_ <= 0)
            throw std::runtime_error("SpectralNormalization: power_iterations must be > 0");
        name = "spectral_normalization";
        if (!inner_->declared_input_shape().empty())
            declared_input_shape_ = inner_->declared_input_shape();
    }

    std::string type() const override { return "SpectralNormalization"; }

    void build(const Shape& in) override {
        input_shape_ = in;
        if (!inner_->built() || inner_->input_shape() != in) inner_->build(in);
        output_shape_ = inner_->output_shape();
        torch::Tensor* w_ptr = inner_->kernel_weight_ptr();
        if (!w_ptr || !w_ptr->defined())
            throw std::runtime_error("SpectralNormalization: wrapped layer '" + inner_->type() +
                                     "' has no kernel/embeddings weight");
        const int64_t out_dim = w_ptr->size(0);
        // 与 Keras 3 一致：用固定 RNG 引擎初始化单位向量 u（不可训练状态）
        Tensor u_init = random::normal({1, static_cast<int>(out_dim)}, 0.0f, 1.0f);
        u_ = torch::empty({1, out_dim}, kt::f32());
        kt::assign_param(u_, u_init);
        {
            torch::NoGradGuard ng;
            auto norm = u_.norm(2).clamp_min(static_cast<double>(eps_));
            u_.div_(norm);
        }
        built_ = true;
    }

    torch::Tensor forward(torch::Tensor x, bool training) override {
        if (!built_) build(detail::keras_sample_shape(x));
        torch::Tensor* w_ptr = inner_->kernel_weight_ptr();
        torch::Tensor orig_w = *w_ptr;
        auto w_mat = orig_w.reshape({orig_w.size(0), -1});

        torch::Tensor u, v;
        {
            torch::NoGradGuard ng;
            auto w_det = w_mat.detach();
            u = u_;
            for (int i = 0; i < power_iterations_; ++i) {
                v = torch::matmul(u, w_det);
                v = v / v.norm(2).clamp_min(static_cast<double>(eps_));
                u = torch::matmul(v, w_det.t());
                u = u / u.norm(2).clamp_min(static_cast<double>(eps_));
            }
            if (training && trainable) u_.copy_(u);
        }

        // σ = u · W · v^T 保留在计算图中，使 autograd 按 Miyato et al. (2018) 精确求导
        auto sigma = torch::matmul(torch::matmul(u, w_mat), v.t()).squeeze();
        auto w_sn = orig_w / sigma.clamp_min(static_cast<double>(eps_));
        if (orig_w.dim() == 4 && orig_w.is_contiguous(torch::MemoryFormat::ChannelsLast))
            w_sn = w_sn.contiguous(torch::MemoryFormat::ChannelsLast);

        // 临时替换内部层权重指针，确保异常安全地恢复原始叶子参数
        struct WeightRestoreGuard {
            torch::Tensor* ptr;
            torch::Tensor orig;
            ~WeightRestoreGuard() { *ptr = std::move(orig); }
        } guard{w_ptr, orig_w};

        *w_ptr = std::move(w_sn);
        return inner_->forward(std::move(x), training);
    }

    torch::Tensor regularization_loss() const override { return inner_->regularization_loss(); }

    std::vector<Param> params() const override {
        std::vector<Param> out = inner_->params();
        if (built_ && u_.defined()) out.push_back({"vector_u", u_, false});
        return out;
    }

    std::vector<std::string> cfg() const override {
        std::vector<std::string> out = {"power_iterations=" + detail::fmt(power_iterations_),
                                        "eps=" + detail::fmt(eps_),
                                        "inner_type=" + inner_->type()};
        for (const auto& t : inner_->cfg()) out.push_back("inner." + t);
        return out;
    }

private:
    LayerPtr inner_;
    int power_iterations_;
    float eps_;
    torch::Tensor u_;
};

inline InputHandle Input(Shape shape) {
    auto l = std::make_shared<InputLayer>(shape);
    auto node = std::make_shared<SymbolicNode>();
    node->layer = l;
    return InputHandle(l, SymbolicTensor{std::move(node), std::move(shape)});
}
inline InputHandle Input(int dim) { return Input(Shape{dim}); }
inline InputHandle Input(std::initializer_list<int> shape) { return Input(Shape(shape)); }
inline InputHandle Input(const InputOptions& opts) {
    auto h = Input(opts.shape);
    if (!opts.name.empty()) h->name = opts.name;
    return h;
}

inline LayerHandle Dense(int units, std::string activation = "linear", bool use_bias = true,
                         std::string kernel_initializer = "glorot_uniform",
                         std::string bias_initializer = "zeros") {
    return std::make_shared<DenseLayer>(units, std::move(activation), use_bias,
                                        std::move(kernel_initializer),
                                        std::move(bias_initializer));
}
inline LayerHandle Dense(int units, const DenseOptions& opts) {
    auto l = std::make_shared<DenseLayer>(units, opts.activation, opts.use_bias,
                                          opts.kernel_initializer, opts.bias_initializer,
                                          opts.kernel_regularizer, opts.bias_regularizer);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle Conv2D(int filters, ShapeOrInt kernel_size, ShapeOrInt strides = Shape{1, 1},
                          std::string padding = "valid", std::string activation = "linear",
                          bool use_bias = true, std::string kernel_initializer = "glorot_uniform",
                          std::string bias_initializer = "zeros") {
    return std::make_shared<Conv2DLayer>(filters, kernel_size.value, strides.value,
                                         std::move(padding), std::move(activation), use_bias,
                                         std::move(kernel_initializer),
                                         std::move(bias_initializer));
}
inline LayerHandle Conv2D(int filters, ShapeOrInt kernel_size, const Conv2DOptions& opts) {
    auto l = std::make_shared<Conv2DLayer>(filters, kernel_size.value, opts.strides.value,
                                           opts.padding, opts.activation, opts.use_bias,
                                           opts.kernel_initializer, opts.bias_initializer,
                                           opts.kernel_regularizer, opts.bias_regularizer);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

// Conv2D(32, {3,3}, "relu")：第三个参数是激活名（和 keras-cpp 的便捷重载同义）
template <typename A, typename = std::enable_if_t<std::is_convertible_v<std::decay_t<A>, std::string>>>
inline LayerHandle Conv2D(int filters, ShapeOrInt kernel_size, A&& activation,
                          bool use_bias = true) {
    return Conv2D(filters, std::move(kernel_size), Shape{1, 1}, std::string("valid"),
                  std::string(std::forward<A>(activation)), use_bias);
}

inline LayerHandle Conv2DTranspose(int filters, ShapeOrInt kernel_size,
                                   ShapeOrInt strides = Shape{1, 1},
                                   std::string padding = "valid", std::string activation = "linear",
                                   bool use_bias = true,
                                   std::string kernel_initializer = "glorot_uniform",
                                   std::string bias_initializer = "zeros") {
    return std::make_shared<Conv2DTransposeLayer>(
        filters, kernel_size.value, strides.value, std::move(padding), std::move(activation),
        use_bias, std::move(kernel_initializer), std::move(bias_initializer));
}
inline LayerHandle Conv2DTranspose(int filters, ShapeOrInt kernel_size,
                                   const Conv2DTransposeOptions& opts) {
    auto l = std::make_shared<Conv2DTransposeLayer>(
        filters, kernel_size.value, opts.strides.value, opts.padding, opts.activation,
        opts.use_bias, opts.kernel_initializer, opts.bias_initializer, opts.kernel_regularizer,
        opts.bias_regularizer);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle MaxPooling2D(ShapeOrInt pool_size = Shape{2, 2}, Shape strides = {},
                                std::string padding = "valid") {
    return std::make_shared<MaxPooling2DLayer>(pool_size.value, std::move(strides),
                                               std::move(padding));
}
inline LayerHandle MaxPooling2D(const Pooling2DOptions& opts) {
    return std::make_shared<MaxPooling2DLayer>(opts.pool_size.value, opts.strides, opts.padding);
}

inline LayerHandle AveragePooling2D(ShapeOrInt pool_size = Shape{2, 2}, Shape strides = {},
                                    std::string padding = "valid") {
    return std::make_shared<AveragePooling2DLayer>(pool_size.value, std::move(strides),
                                                   std::move(padding));
}
inline LayerHandle AveragePooling2D(const Pooling2DOptions& opts) {
    return std::make_shared<AveragePooling2DLayer>(opts.pool_size.value, opts.strides, opts.padding);
}

inline LayerHandle UpSampling2D(ShapeOrInt size = Shape{2, 2},
                                std::string interpolation = "nearest") {
    return std::make_shared<UpSampling2DLayer>(size.value, std::move(interpolation));
}
inline LayerHandle UpSampling2D(const UpSampling2DOptions& opts) {
    return std::make_shared<UpSampling2DLayer>(opts.size.value, opts.interpolation);
}

inline LayerHandle ZeroPadding2D(ShapeOrInt padding = Shape{1, 1}) {
    return std::make_shared<ZeroPadding2DLayer>(padding.value);
}

inline LayerHandle GlobalAveragePooling2D() {
    return std::make_shared<GlobalAveragePooling2DLayer>();
}
inline LayerHandle GlobalMaxPooling2D() { return std::make_shared<GlobalMaxPooling2DLayer>(); }
inline LayerHandle Flatten() { return std::make_shared<FlattenLayer>(); }
inline LayerHandle Dropout(float rate) { return std::make_shared<DropoutLayer>(rate); }
inline LayerHandle Dropout(const DropoutOptions& opts) {
    return std::make_shared<DropoutLayer>(opts.rate);
}
inline LayerHandle Activation(const std::string& name) {
    return std::make_shared<ActivationLayer>(name);
}
inline LayerHandle Reshape(Shape target) { return std::make_shared<ReshapeLayer>(std::move(target)); }
inline LayerHandle BatchNormalization(float momentum = 0.99f, float epsilon = 1e-3f,
                                      bool center = true, bool scale = true) {
    return std::make_shared<BatchNormalizationLayer>(momentum, epsilon, center, scale);
}
inline LayerHandle BatchNormalization(const BatchNormalizationOptions& opts) {
    auto l = std::make_shared<BatchNormalizationLayer>(opts.momentum, opts.epsilon, opts.center,
                                                       opts.scale);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}
inline LayerHandle LeakyReLU(float alpha = 0.3f) { return std::make_shared<LeakyReLULayer>(alpha); }
inline LayerHandle ELU(float alpha = 1.0f) { return std::make_shared<ELULayer>(alpha); }
inline LayerHandle Softmax() { return std::make_shared<SoftmaxLayer>(); }

inline LayerHandle Add() { return std::make_shared<AddLayer>(); }
inline LayerHandle Concatenate(int axis = -1) { return std::make_shared<ConcatenateLayer>(axis); }

inline LayerHandle Embedding(int input_dim, int output_dim) {
    return std::make_shared<EmbeddingLayer>(input_dim, output_dim);
}
inline LayerHandle Embedding(const EmbeddingOptions& opts) {
    auto l = std::make_shared<EmbeddingLayer>(opts.input_dim, opts.output_dim);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle LayerNormalization(float epsilon = 1e-3f, bool center = true, bool scale = true) {
    return std::make_shared<LayerNormalizationLayer>(epsilon, center, scale);
}
inline LayerHandle LayerNormalization(const LayerNormalizationOptions& opts) {
    auto l = std::make_shared<LayerNormalizationLayer>(opts.epsilon, opts.center, opts.scale);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle LSTM(int units, std::string activation = "tanh",
                        std::string recurrent_activation = "sigmoid", bool return_sequences = false,
                        bool use_bias = true) {
    return std::make_shared<LSTMLayer>(units, std::move(activation),
                                       std::move(recurrent_activation), return_sequences,
                                       use_bias);
}
inline LayerHandle LSTM(int units, bool return_sequences) {
    return LSTM(units, std::string("tanh"), std::string("sigmoid"), return_sequences, true);
}
inline LayerHandle LSTM(int units, const LSTMOptions& opts) {
    auto l = std::make_shared<LSTMLayer>(units, opts.activation, opts.recurrent_activation,
                                         opts.return_sequences, opts.use_bias);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle GRU(int units, bool return_sequences = false, bool use_bias = true) {
    return std::make_shared<GRULayer>(units, return_sequences, use_bias);
}
inline LayerHandle GRU(int units, const GRUOptions& opts) {
    auto l = std::make_shared<GRULayer>(units, opts.return_sequences, opts.use_bias);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}

inline LayerHandle Conv1D(int filters, int kernel_size, int strides = 1,
                          std::string padding = "valid", std::string activation = "linear",
                          bool use_bias = true) {
    return std::make_shared<Conv1DLayer>(filters, kernel_size, strides, std::move(padding),
                                         std::move(activation), use_bias);
}
inline LayerHandle Conv1D(int filters, int kernel_size, const Conv1DOptions& opts) {
    auto l = std::make_shared<Conv1DLayer>(filters, kernel_size, opts.strides, opts.padding,
                                           opts.activation, opts.use_bias);
    if (!opts.input_shape.empty()) l->set_declared_input_shape(opts.input_shape);
    return l;
}
inline LayerHandle MaxPooling1D(int pool_size = 2, int strides = 0, std::string padding = "valid") {
    return std::make_shared<MaxPooling1DLayer>(pool_size, strides, std::move(padding));
}
inline LayerHandle GlobalAveragePooling1D() {
    return std::make_shared<GlobalAveragePooling1DLayer>();
}

inline LayerHandle SpectralNormalization(LayerPtr layer, int power_iterations = 1,
                                         float eps = 1e-12f) {
    return std::make_shared<SpectralNormalizationLayer>(std::move(layer), power_iterations, eps);
}
inline LayerHandle SpectralNormalization(LayerPtr layer,
                                         const SpectralNormalizationOptions& opts) {
    return std::make_shared<SpectralNormalizationLayer>(std::move(layer), opts.power_iterations,
                                                        opts.eps);
}

// ===========================================================================
//  文本配置 <-> 层对象（save/load 用）
// ===========================================================================
namespace detail {

inline std::map<std::string, std::string> parse_kv(const std::vector<std::string>& tokens) {
    std::map<std::string, std::string> kv;
    for (const auto& t : tokens) {
        const size_t eq = t.find('=');
        if (eq == std::string::npos) continue;
        kv[t.substr(0, eq)] = t.substr(eq + 1);
    }
    return kv;
}

inline std::string get_s(const std::map<std::string, std::string>& kv, const std::string& k,
                         const std::string& fallback) {
    auto it = kv.find(k);
    return it == kv.end() ? fallback : it->second;
}
inline int get_i(const std::map<std::string, std::string>& kv, const std::string& k, int fallback) {
    auto it = kv.find(k);
    return it == kv.end() ? fallback : std::atoi(it->second.c_str());
}
inline float get_f(const std::map<std::string, std::string>& kv, const std::string& k,
                   float fallback) {
    auto it = kv.find(k);
    return it == kv.end() ? fallback : static_cast<float>(std::atof(it->second.c_str()));
}
inline bool get_b(const std::map<std::string, std::string>& kv, const std::string& k, bool fallback) {
    auto it = kv.find(k);
    return it == kv.end() ? fallback : (it->second != "0");
}

}  // namespace detail

// 由类型名 + 配置片段重建层；未知类型返回 nullptr（调用方决定怎么报错）
inline LayerPtr layer_from_cfg(const std::string& type, const std::vector<std::string>& tokens) {
    const auto kv = detail::parse_kv(tokens);
    if (type == "Input") return Input(kt::shape_from_csv(detail::get_s(kv, "shape", "")));
    if (type == "Dense")
        return Dense(detail::get_i(kv, "units", 1), detail::get_s(kv, "activation", "linear"),
                     detail::get_b(kv, "use_bias", true));
    if (type == "Conv2D")
        return Conv2D(detail::get_i(kv, "filters", 1), kt::shape_from_csv(detail::get_s(kv, "kernel", "3,3")),
                      kt::shape_from_csv(detail::get_s(kv, "strides", "1,1")),
                      detail::get_s(kv, "padding", "valid"),
                      detail::get_s(kv, "activation", "linear"),
                      detail::get_b(kv, "use_bias", true));
    if (type == "MaxPooling2D")
        return MaxPooling2D(kt::shape_from_csv(detail::get_s(kv, "pool", "2,2")),
                            kt::shape_from_csv(detail::get_s(kv, "strides", "")),
                            detail::get_s(kv, "padding", "valid"));
    if (type == "AveragePooling2D")
        return AveragePooling2D(kt::shape_from_csv(detail::get_s(kv, "pool", "2,2")),
                                kt::shape_from_csv(detail::get_s(kv, "strides", "")),
                                detail::get_s(kv, "padding", "valid"));
    if (type == "GlobalAveragePooling2D") return GlobalAveragePooling2D();
    if (type == "GlobalMaxPooling2D") return GlobalMaxPooling2D();
    if (type == "Flatten") return Flatten();
    if (type == "Dropout") return Dropout(detail::get_f(kv, "rate", 0.0f));
    if (type == "BatchNormalization")
        return BatchNormalization(detail::get_f(kv, "momentum", 0.99f),
                                  detail::get_f(kv, "epsilon", 1e-3f),
                                  detail::get_b(kv, "center", true),
                                  detail::get_b(kv, "scale", true));
    if (type == "Activation") return Activation(detail::get_s(kv, "activation", "linear"));
    if (type == "Reshape") return Reshape(kt::shape_from_csv(detail::get_s(kv, "shape", "")));
    if (type == "LeakyReLU") return LeakyReLU(detail::get_f(kv, "alpha", 0.3f));
    if (type == "ELU") return ELU(detail::get_f(kv, "alpha", 1.0f));
    if (type == "Softmax") return Softmax();
    if (type == "LSTM")
        return LSTM(detail::get_i(kv, "units", 1), detail::get_s(kv, "activation", "tanh"),
                    detail::get_s(kv, "recurrent_activation", "sigmoid"),
                    detail::get_b(kv, "return_sequences", false),
                    detail::get_b(kv, "use_bias", true));
    if (type == "Conv2DTranspose")
        return Conv2DTranspose(detail::get_i(kv, "filters", 1),
                               kt::shape_from_csv(detail::get_s(kv, "kernel", "3,3")),
                               kt::shape_from_csv(detail::get_s(kv, "strides", "1,1")),
                               detail::get_s(kv, "padding", "valid"),
                               detail::get_s(kv, "activation", "linear"),
                               detail::get_b(kv, "use_bias", true));
    if (type == "UpSampling2D")
        return UpSampling2D(kt::shape_from_csv(detail::get_s(kv, "size", "2,2")),
                            detail::get_s(kv, "interpolation", "nearest"));
    if (type == "ZeroPadding2D")
        return ZeroPadding2D(kt::shape_from_csv(detail::get_s(kv, "padding", "1,1")));
    if (type == "Add") return Add();
    if (type == "Concatenate") return Concatenate(detail::get_i(kv, "axis", -1));
    if (type == "Embedding")
        return Embedding(detail::get_i(kv, "input_dim", 1), detail::get_i(kv, "output_dim", 1));
    if (type == "LayerNormalization")
        return LayerNormalization(detail::get_f(kv, "epsilon", 1e-3f),
                                  detail::get_b(kv, "center", true),
                                  detail::get_b(kv, "scale", true));
    if (type == "GRU")
        return GRU(detail::get_i(kv, "units", 1), detail::get_b(kv, "return_sequences", false),
                   detail::get_b(kv, "use_bias", true));
    if (type == "Conv1D")
        return Conv1D(detail::get_i(kv, "filters", 1), detail::get_i(kv, "kernel", 3),
                      detail::get_i(kv, "strides", 1), detail::get_s(kv, "padding", "valid"),
                      detail::get_s(kv, "activation", "linear"),
                      detail::get_b(kv, "use_bias", true));
    if (type == "MaxPooling1D")
        return MaxPooling1D(detail::get_i(kv, "pool", 2), detail::get_i(kv, "strides", 0),
                            detail::get_s(kv, "padding", "valid"));
    if (type == "GlobalAveragePooling1D") return GlobalAveragePooling1D();
    if (type == "SpectralNormalization") {
        const std::string inner_type = detail::get_s(kv, "inner_type", "");
        std::vector<std::string> inner_toks;
        for (const auto& t : tokens) {
            if (t.rfind("inner.", 0) == 0) inner_toks.push_back(t.substr(6));
        }
        LayerPtr inner = layer_from_cfg(inner_type, inner_toks);
        if (!inner) return nullptr;
        return SpectralNormalization(std::move(inner), detail::get_i(kv, "power_iterations", 1),
                                     detail::get_f(kv, "eps", 1e-12f));
    }
    return nullptr;
}

}  // namespace keras
