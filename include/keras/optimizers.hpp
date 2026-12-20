// ============================================================================
//  keras-torch : optimizers.hpp
//
//  优化器只是“配置对象”：真正的更新由 torch::optim::* 做（autograd 负责梯度）。
//  用法和 keras-cpp 完全一样：
//      model.compile("adam", "sparse_categorical_crossentropy", {"accuracy"});
//      model.compile(Adam(0.001), "sparse_categorical_crossentropy", {"accuracy"});
//      model.compile(SGD(0.01, 0.9), "...", {"accuracy"});
//  字符串形式的大小写/下划线/空格都不敏感。
// ============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "torch_backend.hpp"

namespace keras {

// ---------------------------------------------------------------------------
// 优化器描述对象（不含任何状态，只描述“怎么建”）
// ---------------------------------------------------------------------------
class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual std::string type() const = 0;
    virtual std::shared_ptr<torch::optim::Optimizer> create(const std::vector<torch::Tensor>& params) = 0;
    virtual std::map<std::string, float> config() const = 0;

    float learning_rate() const { return lr_; }
    virtual void set_learning_rate(float lr) { lr_ = lr; }

    float weight_decay() const { return weight_decay_; }
    float clipnorm() const { return clipnorm_; }
    float clipvalue() const { return clipvalue_; }
    float global_clipnorm() const { return global_clipnorm_; }

    // 在 loss.backward() 之后、step() 之前执行梯度裁剪（与 Keras 语义一致）
    void clip_gradients(const std::vector<torch::Tensor>& params) const {
        if (clipvalue_ > 0.0f) {
            for (const auto& p : params) {
                if (p.grad().defined()) p.grad().clamp_(-clipvalue_, clipvalue_);
            }
        }
        if (clipnorm_ > 0.0f) {
            for (const auto& p : params) {
                if (!p.grad().defined()) continue;
                const double n = p.grad().norm(2).item<double>();
                if (n > clipnorm_) {
                    p.grad().mul_(static_cast<double>(clipnorm_) / (n + 1e-6));
                }
            }
        }
        if (global_clipnorm_ > 0.0f) {
            std::vector<torch::Tensor> with_grad;
            with_grad.reserve(params.size());
            for (const auto& p : params)
                if (p.grad().defined()) with_grad.push_back(p);
            if (!with_grad.empty())
                torch::nn::utils::clip_grad_norm_(with_grad, static_cast<double>(global_clipnorm_));
        }
    }

protected:
    float lr_ = 0.001f;
    float weight_decay_ = 0.0f;
    float clipnorm_ = 0.0f;
    float clipvalue_ = 0.0f;
    float global_clipnorm_ = 0.0f;
};

using OptPtr = std::shared_ptr<Optimizer>;

struct SGDOptions {
    float learning_rate = 0.01f;
    float momentum = 0.0f;
    bool nesterov = false;
    float weight_decay = 0.0f;
    float clipnorm = 0.0f;
    float clipvalue = 0.0f;
    float global_clipnorm = 0.0f;
};

struct AdamOptions {
    float learning_rate = 0.001f;
    float beta_1 = 0.9f;
    float beta_2 = 0.999f;
    float epsilon = 1e-7f;
    bool amsgrad = false;
    float weight_decay = 0.0f;
    float clipnorm = 0.0f;
    float clipvalue = 0.0f;
    float global_clipnorm = 0.0f;
};

struct RMSpropOptions {
    float learning_rate = 0.001f;
    float rho = 0.9f;
    float momentum = 0.0f;
    float epsilon = 1e-7f;
    bool centered = false;
    float weight_decay = 0.0f;
    float clipnorm = 0.0f;
    float clipvalue = 0.0f;
    float global_clipnorm = 0.0f;
};

struct AdagradOptions {
    float learning_rate = 0.001f;
    float epsilon = 1e-7f;
    float weight_decay = 0.0f;
    float clipnorm = 0.0f;
    float clipvalue = 0.0f;
    float global_clipnorm = 0.0f;
};

class SGDOptimizer : public Optimizer {
public:
    explicit SGDOptimizer(float learning_rate = 0.01f, float momentum = 0.0f,
                          bool nesterov = false)
        : momentum_(momentum), nesterov_(nesterov) {
        lr_ = learning_rate;
    }
    explicit SGDOptimizer(const SGDOptions& opts)
        : momentum_(opts.momentum), nesterov_(opts.nesterov) {
        lr_ = opts.learning_rate;
        weight_decay_ = opts.weight_decay;
        clipnorm_ = opts.clipnorm;
        clipvalue_ = opts.clipvalue;
        global_clipnorm_ = opts.global_clipnorm;
    }
    std::string type() const override { return "SGD"; }
    std::shared_ptr<torch::optim::Optimizer> create(const std::vector<torch::Tensor>& params) override {
        torch::optim::SGDOptions o(lr_);
        o.momentum(momentum_);
        o.nesterov(nesterov_);
        if (weight_decay_ > 0.0f) o.weight_decay(weight_decay_);
        return std::make_shared<torch::optim::SGD>(params, o);
    }
    std::map<std::string, float> config() const override {
        return {{"learning_rate", lr_}, {"momentum", momentum_}, {"nesterov", nesterov_ ? 1.0f : 0.0f}};
    }

private:
    float momentum_;
    bool nesterov_;
};

class AdamOptimizer : public Optimizer {
public:
    explicit AdamOptimizer(float learning_rate = 0.001f, float beta_1 = 0.9f, float beta_2 = 0.999f,
                           float epsilon = 1e-7f)
        : beta1_(beta_1), beta2_(beta_2), eps_(epsilon) {
        lr_ = learning_rate;
    }
    explicit AdamOptimizer(const AdamOptions& opts)
        : beta1_(opts.beta_1), beta2_(opts.beta_2), eps_(opts.epsilon), amsgrad_(opts.amsgrad) {
        lr_ = opts.learning_rate;
        weight_decay_ = opts.weight_decay;
        clipnorm_ = opts.clipnorm;
        clipvalue_ = opts.clipvalue;
        global_clipnorm_ = opts.global_clipnorm;
    }
    std::string type() const override { return "Adam"; }
    std::shared_ptr<torch::optim::Optimizer> create(const std::vector<torch::Tensor>& params) override {
        torch::optim::AdamOptions o(lr_);
        o.betas(std::make_tuple(static_cast<double>(beta1_), static_cast<double>(beta2_)));
        o.eps(static_cast<double>(eps_));
        o.amsgrad(amsgrad_);
        if (weight_decay_ > 0.0f) o.weight_decay(weight_decay_);
        return std::make_shared<torch::optim::Adam>(params, o);
    }
    std::map<std::string, float> config() const override {
        return {{"learning_rate", lr_}, {"beta_1", beta1_}, {"beta_2", beta2_}, {"epsilon", eps_}};
    }

private:
    float beta1_, beta2_, eps_;
    bool amsgrad_ = false;
};

class RMSpropOptimizer : public Optimizer {
public:
    explicit RMSpropOptimizer(float learning_rate = 0.001f, float rho = 0.9f, float epsilon = 1e-7f)
        : rho_(rho), eps_(epsilon) {
        lr_ = learning_rate;
    }
    explicit RMSpropOptimizer(const RMSpropOptions& opts)
        : rho_(opts.rho), momentum_(opts.momentum), eps_(opts.epsilon), centered_(opts.centered) {
        lr_ = opts.learning_rate;
        weight_decay_ = opts.weight_decay;
        clipnorm_ = opts.clipnorm;
        clipvalue_ = opts.clipvalue;
        global_clipnorm_ = opts.global_clipnorm;
    }
    std::string type() const override { return "RMSprop"; }
    std::shared_ptr<torch::optim::Optimizer> create(const std::vector<torch::Tensor>& params) override {
        torch::optim::RMSpropOptions o(lr_);
        o.alpha(static_cast<double>(rho_));
        o.momentum(static_cast<double>(momentum_));
        o.eps(static_cast<double>(eps_));
        o.centered(centered_);
        if (weight_decay_ > 0.0f) o.weight_decay(weight_decay_);
        return std::make_shared<torch::optim::RMSprop>(params, o);
    }
    std::map<std::string, float> config() const override {
        return {{"learning_rate", lr_}, {"rho", rho_}, {"epsilon", eps_}};
    }

private:
    float rho_, momentum_ = 0.0f, eps_;
    bool centered_ = false;
};

class AdagradOptimizer : public Optimizer {
public:
    explicit AdagradOptimizer(float learning_rate = 0.001f, float epsilon = 1e-7f) : eps_(epsilon) {
        lr_ = learning_rate;
    }
    explicit AdagradOptimizer(const AdagradOptions& opts) : eps_(opts.epsilon) {
        lr_ = opts.learning_rate;
        weight_decay_ = opts.weight_decay;
        clipnorm_ = opts.clipnorm;
        clipvalue_ = opts.clipvalue;
        global_clipnorm_ = opts.global_clipnorm;
    }
    std::string type() const override { return "Adagrad"; }
    std::shared_ptr<torch::optim::Optimizer> create(const std::vector<torch::Tensor>& params) override {
        torch::optim::AdagradOptions o(lr_);
        o.eps(static_cast<double>(eps_));
        if (weight_decay_ > 0.0f) o.weight_decay(weight_decay_);
        return std::make_shared<torch::optim::Adagrad>(params, o);
    }
    std::map<std::string, float> config() const override {
        return {{"learning_rate", lr_}, {"epsilon", eps_}};
    }

private:
    float eps_;
};

// ---- 工厂（位置参数 + C++20 指定初始化器）----
inline OptPtr SGD(float learning_rate = 0.01f, float momentum = 0.0f, bool nesterov = false) {
    return std::make_shared<SGDOptimizer>(learning_rate, momentum, nesterov);
}
inline OptPtr SGD(const SGDOptions& opts) { return std::make_shared<SGDOptimizer>(opts); }

inline OptPtr Adam(float learning_rate = 0.001f, float beta_1 = 0.9f, float beta_2 = 0.999f,
                   float epsilon = 1e-7f) {
    return std::make_shared<AdamOptimizer>(learning_rate, beta_1, beta_2, epsilon);
}
inline OptPtr Adam(const AdamOptions& opts) { return std::make_shared<AdamOptimizer>(opts); }

inline OptPtr RMSprop(float learning_rate = 0.001f, float rho = 0.9f, float epsilon = 1e-7f) {
    return std::make_shared<RMSpropOptimizer>(learning_rate, rho, epsilon);
}
inline OptPtr RMSprop(const RMSpropOptions& opts) {
    return std::make_shared<RMSpropOptimizer>(opts);
}

inline OptPtr Adagrad(float learning_rate = 0.001f, float epsilon = 1e-7f) {
    return std::make_shared<AdagradOptimizer>(learning_rate, epsilon);
}
inline OptPtr Adagrad(const AdagradOptions& opts) {
    return std::make_shared<AdagradOptimizer>(opts);
}

// 字符串 -> 优化器；lr < 0 时用各自的默认学习率
inline OptPtr get_optimizer(const std::string& name, float lr = -1.0f) {
    const std::string n = kt::norm_name(name);
    if (n == "sgd") return SGD(lr < 0 ? 0.01f : lr);
    if (n == "adam") return Adam(lr < 0 ? 0.001f : lr);
    if (n == "rmsprop") return RMSprop(lr < 0 ? 0.001f : lr);
    if (n == "adagrad") return Adagrad(lr < 0 ? 0.001f : lr);
    throw std::runtime_error("Unknown optimizer: '" + name +
                             "'. Available: sgd, adam, rmsprop, adagrad");
}

}  // namespace keras
