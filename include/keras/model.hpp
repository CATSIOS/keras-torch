// ============================================================================
//  keras-torch : model.hpp
//
//  Sequential —— 训练循环手写（forward -> loss -> backward -> step），
//  反向传播完全交给 autograd。数据搬运只做一次 memcpy：
//    batch 索引 -> 直接 memcpy 进 channels_last 的 torch 缓冲 -> from_blob 视图
//  于是每个 step 的 host 侧开销只有 100KB 级，跟 268ms 的旧实现比可以忽略。
//
//  打印格式与 keras-cpp 一致：
//    Epoch 1/3
//    469/469 [=============>....] - 12s 26ms/step - loss: 0.1234 - accuracy: 0.9
//    469/469 - 12.34s 26ms/step - loss: 0.1234 - accuracy: 0.9567 - val_loss: ... - val_accuracy: ...
// ============================================================================
#pragma once

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "torch_backend.hpp"
#include "activations.hpp"
#include "losses.hpp"
#include "metrics.hpp"
#include "layers.hpp"
#include "optimizers.hpp"
#include "callbacks.hpp"

namespace keras {

// ---------------------------------------------------------------------------
// 训练历史
// ---------------------------------------------------------------------------
struct History {
    std::map<std::string, std::vector<float>> history;

    std::vector<float>& operator[](const std::string& key) { return history[key]; }
    const std::vector<float>& operator[](const std::string& key) const {
        auto it = history.find(key);
        if (it == history.end()) throw std::runtime_error("History: no key '" + key + "'");
        return it->second;
    }
    bool has(const std::string& key) const { return history.count(key) > 0; }
    float last(const std::string& key) const {
        const auto& v = (*this)[key];
        return v.empty() ? 0.0f : v.back();
    }
    void print() const {
        for (const auto& kv : history) {
            std::cout << kv.first << ": [";
            for (size_t i = 0; i < kv.second.size(); ++i) {
                if (i) std::cout << ", ";
                std::cout << std::fixed << std::setprecision(4) << kv.second[i];
            }
            std::cout << "]\n";
        }
    }
};

class Sequential;

namespace detail {

template <typename T>
struct is_callback_like : std::false_type {};
template <>
struct is_callback_like<std::vector<CallbackPtr>> : std::true_type {};
template <typename T>
struct is_callback_like<std::shared_ptr<T>>
    : std::integral_constant<bool, std::is_base_of<Callback, T>::value> {};

inline void collect_one(std::vector<CallbackPtr>& out, const std::vector<CallbackPtr>& v) {
    for (const auto& c : v) out.push_back(c);
}
inline void collect_one(std::vector<CallbackPtr>& out, const CallbackPtr& c) { out.push_back(c); }
template <typename T, typename = std::enable_if_t<std::is_base_of<Callback, T>::value>>
inline void collect_one(std::vector<CallbackPtr>& out, const std::shared_ptr<T>& c) {
    out.push_back(c);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Keras 3 风格 Options 结构体（C++20 指定初始化器用）
// ---------------------------------------------------------------------------
struct CompileOptions {
    std::shared_ptr<Optimizer> opt;
    std::string optimizer = "rmsprop";
    LossSpec loss;
    std::vector<std::string> metrics = {};
    bool from_logits = false;
};

struct FitOptions {
    int batch_size = 32;
    int epochs = 1;
    int verbose = 1;
    std::vector<CallbackPtr> callbacks = {};
    float validation_split = 0.0f;
    std::pair<Tensor, Tensor> validation_data = {};
    bool shuffle = true;
    int initial_epoch = 0;
};

struct EvaluateOptions {
    int batch_size = 32;
    int verbose = 1;
};

struct PredictOptions {
    int batch_size = 32;
    int verbose = 0;
};

class Sequential;

namespace detail {

inline void assign_unique_layer_name(const std::vector<LayerPtr>& existing, const LayerPtr& layer) {
    const std::string base = layer->name.empty() ? layer->type() : layer->name;
    int count = 0;
    for (const auto& l : existing)
        if (l->name == base || l->name.rfind(base + "_", 0) == 0) ++count;
    if (count > 0) layer->name = base + "_" + std::to_string(count);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// BaseModel：Sequential 与 Functional Model 共享的编译/训练/评估/权重/存盘底座
// ---------------------------------------------------------------------------
class BaseModel : public TrainableModel {
public:
    std::vector<LayerPtr> layers;
    std::shared_ptr<Optimizer> optimizer;
    std::string loss_name;
    bool loss_from_logits_ = false;
    std::vector<std::string> metric_names;

    Shape input_shape_;   // 不含 batch
    Shape output_shape_;
    bool built_ = false;
    bool trainable = true;
    bool stop_training = false;

    virtual void build(const Shape& input_shape) = 0;
    virtual void ensure_built_from_input() = 0;
    virtual void ensure_built(const Tensor& x) = 0;
    virtual torch::Tensor forward(torch::Tensor x, bool training) = 0;

    // 冻结/解冻整个模型（对应 Keras 的 model.trainable = False/True）
    void set_trainable(bool t) {
        trainable = t;
        for (auto& l : layers) l->trainable = t;
    }

    // ---- compile ----
    void compile(std::shared_ptr<Optimizer> opt, const LossSpec& loss,
                 std::vector<std::string> metric_list = {}) {
        if (!opt) throw std::runtime_error("compile: optimizer is null");
        kt::validate_loss_name(loss.name);
        for (const auto& m : metric_list) kt::validate_metric_name(m);
        optimizer = std::move(opt);
        loss_name = loss.name;
        loss_from_logits_ = loss.from_logits;
        metric_names = std::move(metric_list);
        ensure_built_from_input();
        if (built_) {
            collect_params();
            if (!params_.empty()) {
                torch_optimizer_ = optimizer->create(params_);
                applied_lr_ = static_cast<float>(optimizer->learning_rate());
            } else {
                torch_optimizer_.reset();
            }
        }
    }

    void compile(const std::string& opt_name, const LossSpec& loss,
                 std::vector<std::string> metric_list = {}, float lr = -1.0f) {
        compile(get_optimizer(opt_name, lr), loss, std::move(metric_list));
    }

    void compile(const CompileOptions& opts) {
        LossSpec ls = opts.loss;
        if (opts.from_logits) ls.from_logits = true;
        if (opts.opt) {
            compile(opts.opt, ls, opts.metrics);
        } else {
            compile(opts.optimizer, ls, opts.metrics);
        }
    }

    // ---- fit ----
    History fit(const Tensor& x, const Tensor& y, int epochs = 1, int batch_size = 32,
                int verbose = 1, const std::vector<CallbackPtr>& callbacks = {}) {
        return fit_impl(x, y, epochs, batch_size, verbose, nullptr, nullptr, callbacks, true, 0);
    }

    History fit(const Tensor& x, const Tensor& y, int epochs, int batch_size, int verbose,
                const Tensor& val_x, const Tensor& val_y,
                const std::vector<CallbackPtr>& callbacks = {}) {
        return fit_impl(x, y, epochs, batch_size, verbose, &val_x, &val_y, callbacks, true, 0);
    }

    History fit(const Tensor& x, const Tensor& y, int epochs, int batch_size, int verbose,
                float validation_split) {
        return fit_with_split(x, y, epochs, batch_size, verbose, validation_split, {}, true, 0);
    }

    History fit(const Tensor& x, const Tensor& y, const FitOptions& opts) {
        if (opts.validation_data.first.size() > 0) {
            return fit_impl(x, y, opts.epochs, opts.batch_size, opts.verbose,
                            &opts.validation_data.first, &opts.validation_data.second,
                            opts.callbacks, opts.shuffle, opts.initial_epoch);
        }
        if (opts.validation_split > 0.0f) {
            return fit_with_split(x, y, opts.epochs, opts.batch_size, opts.verbose,
                                  opts.validation_split, opts.callbacks, opts.shuffle,
                                  opts.initial_epoch);
        }
        return fit_impl(x, y, opts.epochs, opts.batch_size, opts.verbose, nullptr, nullptr,
                        opts.callbacks, opts.shuffle, opts.initial_epoch);
    }

    // 带任意回调的糖：fit(x,y,e,b,v,xv,yv,EarlyStopping(...)) / (..., BestModel(...))
    template <typename C0, typename... Cs,
              typename = std::enable_if_t<detail::is_callback_like<std::decay_t<C0>>::value>>
    History fit(const Tensor& x, const Tensor& y, int epochs, int batch_size, int verbose,
                const Tensor& val_x, const Tensor& val_y, C0&& c0, Cs&&... cs) {
        std::vector<CallbackPtr> cbs;
        detail::collect_one(cbs, std::forward<C0>(c0));
        (detail::collect_one(cbs, std::forward<Cs>(cs)), ...);
        return fit_impl(x, y, epochs, batch_size, verbose, &val_x, &val_y, cbs, true, 0);
    }

    template <typename C0, typename... Cs,
              typename = std::enable_if_t<detail::is_callback_like<std::decay_t<C0>>::value>>
    History fit(const Tensor& x, const Tensor& y, int epochs, int batch_size, int verbose,
                C0&& c0, Cs&&... cs) {
        std::vector<CallbackPtr> cbs;
        detail::collect_one(cbs, std::forward<C0>(c0));
        (detail::collect_one(cbs, std::forward<Cs>(cs)), ...);
        return fit_impl(x, y, epochs, batch_size, verbose, nullptr, nullptr, cbs, true, 0);
    }

    // ---- evaluate / predict ----
    std::map<std::string, float> evaluate(const Tensor& x, const Tensor& y,
                                          int batch_size = 32, int verbose = 1) {
        kt::initialized();
        if (loss_name.empty())
            throw std::runtime_error("evaluate: call compile(optimizer, loss) first");
        ensure_built(x);
        const int n = x.dim(0);
        if (n == 0) throw std::runtime_error("evaluate: empty dataset");

        prepare_buffers(x, y, batch_size);
        double loss_sum = 0.0;
        std::map<std::string, double> metric_sum;
        for (const auto& m : metric_names) metric_sum[m] = 0.0;

        const auto t0 = std::chrono::steady_clock::now();
        {
            c10::InferenceMode im;
            for (int begin = 0; begin < n; begin += batch_size) {
                const int count = std::min(batch_size, n - begin);
                fill_batch(x, y, nullptr, begin, count);
                auto xb = xbuf_.narrow(0, 0, count);
                auto yb = ybuf_.narrow(0, 0, count);
                auto pred = forward(xb, false);
                auto loss = kt::compute_loss(loss_name, pred, yb, loss_from_logits_);
                loss_sum += static_cast<double>(loss.item<float>()) * count;
                for (const auto& m : metric_names)
                    metric_sum[m] += static_cast<double>(kt::metric_value(m, pred, yb)) * count;
            }
        }

        std::map<std::string, float> out;
        out["loss"] = static_cast<float>(loss_sum / n);
        for (const auto& m : metric_names) out[m] = static_cast<float>(metric_sum[m] / n);

        if (verbose >= 1) {
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const int steps = (n + batch_size - 1) / batch_size;
            std::cout << " " << n << "/" << n << " - " << std::fixed << std::setprecision(2) << secs
                      << "s " << std::setprecision(0)
                      << (secs * 1000.0 / std::max(steps, 1)) << "ms/step";
            std::cout << std::setprecision(4);
            append_logs(std::cout, out);
            std::cout << "\n";
        }
        return out;
    }

    std::map<std::string, float> evaluate(const Tensor& x, const Tensor& y,
                                          const EvaluateOptions& opts) {
        return evaluate(x, y, opts.batch_size, opts.verbose);
    }

    Tensor predict(const Tensor& x, int batch_size = 32, int verbose = 0) {
        kt::initialized();
        ensure_built(x);
        const int n = x.dim(0);
        if (n == 0) {
            Shape s = output_shape_;
            s.insert(s.begin(), 0);
            return Tensor(s);
        }
        Tensor out;
        int per_sample = 0;
        const auto t0 = std::chrono::steady_clock::now();
        {
            c10::InferenceMode im;
            for (int begin = 0; begin < n; begin += batch_size) {
                const int count = std::min(batch_size, n - begin);
                prepare_x_buffer(x, batch_size);
                fill_x_batch(x, nullptr, begin, count);
                auto xb = xbuf_.narrow(0, 0, count);
                auto pred = forward(xb, false);
                Shape ps = kt::keras_shape_of(pred);
                Tensor chunk = kt::to_keras(pred, ps);
                if (out.size() == 0) {
                    Shape s = ps;
                    s[0] = n;
                    out = Tensor(s);
                    per_sample = chunk.size() / count;
                }
                std::memcpy(out.ptr() + static_cast<long>(begin) * per_sample, chunk.ptr(),
                            static_cast<size_t>(chunk.size()) * sizeof(float));
            }
        }
        if (verbose >= 1) {
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << " " << n << "/" << n << " - " << std::fixed << std::setprecision(2) << secs
                      << "s\n";
        }
        return out;
    }

    Tensor predict(const Tensor& x, const PredictOptions& opts) {
        return predict(x, opts.batch_size, opts.verbose);
    }

    Tensor predict_classes(const Tensor& x, int batch_size = 32) {
        Tensor p = predict(x, batch_size, 0);
        const int rows = p.flatten_rows();
        const int classes = p.last_dim();
        Tensor out({rows});
        for (int r = 0; r < rows; ++r) {
            const float* q = p.ptr() + static_cast<long>(r) * classes;
            int best = 0;
            for (int c = 1; c < classes; ++c)
                if (q[c] > q[best]) best = c;
            out[r] = static_cast<float>(best);
        }
        return out;
    }

    // ---- 概览 ----
    void summary() const {
        std::cout << "Model: \"model\"\n";
        const std::string line = "+" + std::string(32, '-') + "+" + std::string(24, '-') + "+" +
                                 std::string(14, '-') + "+\n";
        std::cout << line;
        std::cout << "| " << std::left << std::setw(31) << "Layer (type)" << "| " << std::setw(23)
                  << "Output Shape" << "| " << std::right << std::setw(13) << "Param #" << "|\n";
        std::cout << line;
        int total = 0;
        for (const auto& l : layers) {
            std::ostringstream nm;
            nm << l->name << " (" << l->type() << ")";
            std::string out_shape =
                l->built() ? shape_to_string_with_batch(l->output_shape()) : std::string("?");
            const int pc = l->count_params();
            total += pc;
            std::cout << "| " << std::left << std::setw(31) << nm.str() << "| " << std::setw(23)
                      << out_shape << "| " << std::right << std::setw(13) << pc << "|\n";
        }
        std::cout << line;
        std::cout << "Total params: " << total << "\n";
        std::cout << "Trainable params: " << count_params(true) << "\n";
        std::cout << "Non-trainable params: " << (total - count_params(true)) << "\n";
    }

    int count_params(bool trainable_only = true) const {
        int n = 0;
        for (const auto& l : layers) {
            if (trainable_only && !l->trainable) continue;
            for (const auto& p : l->params()) {
                if (trainable_only && !p.trainable) continue;
                n += static_cast<int>(p.tensor.numel());
            }
        }
        return n;
    }

    // ---- 权重读写 ----
    std::vector<Tensor> get_weights() const {
        std::vector<Tensor> out;
        for (const auto& l : layers)
            for (const auto& p : l->params()) out.push_back(kt::tensor_to_keras_flat(p.tensor));
        return out;
    }

    void set_weights(const std::vector<Tensor>& ws) {
        size_t i = 0;
        for (const auto& l : layers) {
            auto ps = l->params();
            for (auto& p : ps) {
                if (i >= ws.size()) throw std::runtime_error("set_weights: too few weights");
                if (p.tensor.numel() != ws[i].size())
                    throw std::runtime_error("set_weights: shape mismatch at weight #" +
                                             std::to_string(i));
                kt::assign_param(p.tensor, ws[i]);
                ++i;
            }
        }
    }

    void save_weights(const std::string& path) const {
        if (!built_)
            throw std::runtime_error("save_weights: model is not built yet");
        torch::serialize::OutputArchive ar;
        for (size_t i = 0; i < layers.size(); ++i) {
            for (const auto& p : layers[i]->params()) {
                const std::string key = "L" + std::to_string(i) + "/" + p.name;
                ar.write(key, p.tensor.detach().cpu().contiguous());
            }
        }
        const std::filesystem::path fp(path);
        if (fp.has_parent_path() && !fp.parent_path().empty())
            std::filesystem::create_directories(fp.parent_path());
        ar.save_to(path);
    }

    void load_weights(const std::string& path) {
        if (!built_)
            throw std::runtime_error("load_weights: model must be built before loading weights");
        torch::serialize::InputArchive ar;
        ar.load_from(path);
        for (size_t i = 0; i < layers.size(); ++i) {
            auto ps = layers[i]->params();
            for (auto& p : ps) {
                const std::string key = "L" + std::to_string(i) + "/" + p.name;
                c10::IValue iv;
                if (!ar.try_read(key, iv))
                    throw std::runtime_error("load_weights: missing weight '" + key + "'");
                auto w = iv.toTensor();
                if (!w.sizes().equals(p.tensor.sizes()))
                    throw std::runtime_error("load_weights: weight '" + key + "' shape mismatch");
                torch::NoGradGuard ng;
                p.tensor.copy_(w.to(p.tensor.options()));
            }
        }
    }

    // ---- TrainableModel 接口（给回调） ----
    void stop_now() override { stop_training = true; }
    void save_to(const std::string& path) const override { save_weights(path); }
    std::vector<Tensor> weights_snapshot() const override { return get_weights(); }
    void restore_weights(const std::vector<Tensor>& ws) override { set_weights(ws); }
    std::shared_ptr<Optimizer> current_optimizer() const override { return optimizer; }

    // ---- 单批训练 / 评估（自定义训练循环用） ----
    std::map<std::string, float> train_on_batch(const Tensor& x, const Tensor& y) {
        kt::initialized();
        if (loss_name.empty()) throw std::runtime_error("train_on_batch: call compile(...) first");
        ensure_built(x);
        if (!torch_optimizer_) {
            if (params_.empty())
                throw std::runtime_error("train_on_batch: no trainable parameters");
            torch_optimizer_ = optimizer->create(params_);
            applied_lr_ = static_cast<float>(optimizer->learning_rate());
        }
        prepare_buffers(x, y, x.dim(0));
        fill_batch(x, y, nullptr, 0, x.dim(0));
        auto xb = xbuf_.narrow(0, 0, x.dim(0));
        auto yb = ybuf_.narrow(0, 0, x.dim(0));
        apply_learning_rate();
        torch_optimizer_->zero_grad();
        auto pred = forward(xb, true);
        auto loss = kt::compute_loss(loss_name, pred, yb, loss_from_logits_);
        add_regularization_loss(loss);
        loss.backward();
        optimizer->clip_gradients(params_);
        torch_optimizer_->step();
        std::map<std::string, float> out;
        out["loss"] = loss.item<float>();
        torch::NoGradGuard ng;
        for (const auto& m : metric_names) out[m] = kt::metric_value(m, pred, yb);
        return out;
    }

protected:
    void collect_params() {
        params_.clear();
        for (const auto& l : layers) {
            if (!l->trainable) continue;
            for (const auto& p : l->params())
                if (p.trainable) params_.push_back(p.tensor);
        }
    }

    void add_regularization_loss(torch::Tensor& loss) const {
        for (const auto& l : layers) {
            if (!l->trainable) continue;
            auto r = l->regularization_loss();
            if (r.defined()) loss = loss + r;
        }
    }

    void apply_learning_rate() {
        if (!optimizer || !torch_optimizer_) return;
        const float lr = optimizer->learning_rate();
        if (lr != applied_lr_) {
            kt::set_lr_on_torch_optimizer(*torch_optimizer_, static_cast<double>(lr));
            applied_lr_ = lr;
        }
    }

    void prepare_x_buffer(const Tensor& x, int batch_size) {
        auto opts = kt::f32();
        const Shape ks(x.shape.begin() + 1, x.shape.end());
        x_row_ = 1;
        for (int d : ks) x_row_ *= d;
        if (ks.size() == 3) {
            if (xbuf_.defined() && xbuf_.size(0) == batch_size && xbuf_.size(1) == ks[2] &&
                xbuf_.size(2) == ks[0] && xbuf_.size(3) == ks[1])
                return;
            xbuf_ = torch::empty({batch_size, ks[2], ks[0], ks[1]},
                                 opts.memory_format(torch::MemoryFormat::ChannelsLast));
        } else if (ks.size() == 2) {
            if (xbuf_.defined() && xbuf_.dim() == 3 && xbuf_.size(0) == batch_size &&
                xbuf_.size(1) == ks[0] && xbuf_.size(2) == ks[1])
                return;
            xbuf_ = torch::empty({batch_size, ks[0], ks[1]}, opts);
        } else {
            if (xbuf_.defined() && xbuf_.dim() == 2 && xbuf_.size(0) == batch_size &&
                xbuf_.size(1) == ks[0])
                return;
            xbuf_ = torch::empty({batch_size, ks[0]}, opts);
        }
    }

    void prepare_buffers(const Tensor& x, const Tensor& y, int batch_size) {
        prepare_x_buffer(x, batch_size);
        y_sparse_ = kt::loss_is_sparse_categorical(loss_name);
        if (y_sparse_) {
            if (!ybuf_.defined() || ybuf_.dim() != 1 || ybuf_.size(0) != batch_size ||
                ybuf_.scalar_type() != torch::kLong)
                ybuf_ = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kLong));
            y_row_ = 1;
        } else {
            y_row_ = y.size() / y.dim(0);
            auto opts = kt::f32();
            if (!ybuf_.defined() || ybuf_.scalar_type() != torch::kFloat ||
                ybuf_.numel() != static_cast<int64_t>(batch_size) * y_row_)
                ybuf_ = torch::empty({batch_size, y_row_}, opts);
        }
    }

    void fill_x_batch(const Tensor& x, const int* order, int begin, int count) {
        float* dst = xbuf_.data_ptr<float>();
        for (int i = 0; i < count; ++i) {
            const int idx = order ? order[begin + i] : (begin + i);
            std::memcpy(dst + static_cast<long>(i) * x_row_,
                        x.ptr() + static_cast<long>(idx) * x_row_,
                        static_cast<size_t>(x_row_) * sizeof(float));
        }
    }

    void fill_y_batch(const Tensor& y, const int* order, int begin, int count) {
        if (y_sparse_) {
            int64_t* dst = ybuf_.data_ptr<int64_t>();
            for (int i = 0; i < count; ++i) {
                const int idx = order ? order[begin + i] : (begin + i);
                dst[i] = static_cast<int64_t>(std::llround(y.data[static_cast<size_t>(idx)]));
            }
        } else {
            float* dst = ybuf_.data_ptr<float>();
            for (int i = 0; i < count; ++i) {
                const int idx = order ? order[begin + i] : (begin + i);
                std::memcpy(dst + static_cast<long>(i) * y_row_,
                            y.ptr() + static_cast<long>(idx) * y_row_,
                            static_cast<size_t>(y_row_) * sizeof(float));
            }
        }
    }

    void fill_batch(const Tensor& x, const Tensor& y, const int* order, int begin, int count) {
        fill_x_batch(x, order, begin, count);
        fill_y_batch(y, order, begin, count);
    }

    void append_logs(std::ostream& os, const std::map<std::string, float>& logs) const {
        auto show = [&](const std::string& key) {
            auto it = logs.find(key);
            if (it != logs.end()) os << " - " << key << ": " << it->second;
        };
        show("loss");
        for (const auto& m : metric_names) show(m);
        show("val_loss");
        for (const auto& m : metric_names) show("val_" + m);
        for (const auto& kv : logs) {
            bool known = kv.first == "loss" || kv.first == "val_loss";
            for (const auto& m : metric_names)
                if (kv.first == m || kv.first == "val_" + m) known = true;
            if (!known) os << " - " << kv.first << ": " << kv.second;
        }
    }

    static void print_progress(int step, int steps, std::chrono::steady_clock::time_point t0,
                               double loss_sum, int seen, const std::map<std::string, float>& logs) {
        const int width = 30;
        const int filled = steps > 0 ? step * width / steps : width;
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream os;
        os << "\r" << step << "/" << steps << " [";
        for (int i = 0; i < width; ++i) os << (i < filled ? '=' : (i == filled ? '>' : '.'));
        os << "] - " << std::fixed << std::setprecision(0) << secs << "s "
           << (secs * 1000.0 / std::max(step, 1)) << "ms/step";
        os << std::setprecision(4) << " - loss: " << (loss_sum / std::max(seen, 1));
        for (const auto& kv : logs)
            if (kv.first != "loss") os << " - " << kv.first << ": " << kv.second;
        std::cout << os.str() << std::flush;
    }

    History fit_with_split(const Tensor& x, const Tensor& y, int epochs, int batch_size,
                           int verbose, float validation_split,
                           const std::vector<CallbackPtr>& callbacks, bool shuffle,
                           int initial_epoch) {
        if (validation_split <= 0.0f || validation_split >= 1.0f)
            throw std::runtime_error("fit: validation_split must be between 0 and 1 (exclusive)");
        const int n = x.dim(0);
        if (n < 2) throw std::runtime_error("fit: too few samples to split off a validation set");
        int n_val = static_cast<int>(std::lround(n * validation_split));
        n_val = std::max(1, std::min(n_val, n - 1));
        const int n_tr = n - n_val;
        // 对齐 Keras 3：取末尾 validation_split 比例作为验证集，不参与洗牌
        Tensor x_tr = x.slice_rows(0, n_tr);
        Tensor y_tr = y.slice_rows(0, n_tr);
        Tensor x_val = x.slice_rows(n_tr, n_val);
        Tensor y_val = y.slice_rows(n_tr, n_val);
        return fit_impl(x_tr, y_tr, epochs, batch_size, verbose, &x_val, &y_val, callbacks, shuffle,
                        initial_epoch);
    }

    History fit_impl(const Tensor& x, const Tensor& y, int epochs, int batch_size, int verbose,
                     const Tensor* val_x, const Tensor* val_y,
                     const std::vector<CallbackPtr>& callbacks, bool shuffle, int initial_epoch) {
        kt::initialized();
        if (loss_name.empty() || !optimizer)
            throw std::runtime_error("fit: call compile(optimizer, loss) first");
        if (x.dim(0) != y.dim(0))
            throw std::runtime_error("fit: x has " + std::to_string(x.dim(0)) +
                                     " samples but y has " + std::to_string(y.dim(0)));
        if (epochs <= 0) throw std::runtime_error("fit: epochs must be > 0");
        if (batch_size <= 0) throw std::runtime_error("fit: batch_size must be > 0");
        ensure_built(x);
        const int n = x.dim(0);
        if (n == 0) throw std::runtime_error("fit: empty dataset (the batch dimension of x is 0)");
        if (!torch_optimizer_) {
            if (params_.empty())
                throw std::runtime_error("fit: model has no trainable parameters");
            torch_optimizer_ = optimizer->create(params_);
            applied_lr_ = static_cast<float>(optimizer->learning_rate());
        }

        const int steps = (n + batch_size - 1) / batch_size;
        History hist;
        stop_training = false;
        for (const auto& cb : callbacks) cb->on_train_begin(*this);

        prepare_buffers(x, y, batch_size);

        for (int epoch = initial_epoch; epoch < epochs; ++epoch) {
            for (const auto& cb : callbacks) cb->on_epoch_begin(epoch, *this);

            std::vector<int> order;
            if (shuffle) order = random::permutation(n);
            const int* order_ptr = shuffle ? order.data() : nullptr;

            double loss_sum = 0.0;
            std::map<std::string, double> metric_sum;
            for (const auto& m : metric_names) metric_sum[m] = 0.0;
            const auto t0 = std::chrono::steady_clock::now();

            if (verbose >= 1) std::cout << "Epoch " << (epoch + 1) << "/" << epochs << "\n";

            int step = 0;
            for (int begin = 0; begin < n; begin += batch_size, ++step) {
                const int count = std::min(batch_size, n - begin);
                fill_batch(x, y, order_ptr, begin, count);
                auto xb = xbuf_.narrow(0, 0, count);
                auto yb = ybuf_.narrow(0, 0, count);

                apply_learning_rate();
                torch_optimizer_->zero_grad();
                auto pred = forward(xb, true);
                auto loss = kt::compute_loss(loss_name, pred, yb, loss_from_logits_);
                add_regularization_loss(loss);
                loss.backward();
                optimizer->clip_gradients(params_);
                torch_optimizer_->step();

                const float lv = loss.item<float>();
                loss_sum += static_cast<double>(lv) * count;

                const int every = std::max(1, steps / 50);
                const bool need_print =
                    (verbose >= 1) && (((step + 1) % every == 0) || (step + 1 == steps));
                const bool need_batch_logs = !callbacks.empty() || need_print;

                if (need_batch_logs) {
                    std::map<std::string, float> batch_logs;
                    batch_logs["loss"] = lv;
                    {
                        torch::NoGradGuard ng;
                        for (const auto& m : metric_names) {
                            const float v = kt::metric_value(m, pred, yb);
                            metric_sum[m] += static_cast<double>(v) * count;
                            batch_logs[m] = v;
                        }
                    }
                    for (const auto& cb : callbacks) cb->on_batch_end(step, batch_logs, *this);
                    if (need_print)
                        print_progress(step + 1, steps, t0, loss_sum, begin + count, batch_logs);
                } else if (!metric_names.empty()) {
                    torch::NoGradGuard ng;
                    for (const auto& m : metric_names) {
                        const float v = kt::metric_value(m, pred, yb);
                        metric_sum[m] += static_cast<double>(v) * count;
                    }
                }
            }

            std::map<std::string, float> logs;
            const float epoch_loss = static_cast<float>(loss_sum / n);
            hist["loss"].push_back(epoch_loss);
            logs["loss"] = epoch_loss;
            for (const auto& m : metric_names) {
                const float v = static_cast<float>(metric_sum[m] / n);
                hist[m].push_back(v);
                logs[m] = v;
            }

            if (val_x && val_y) {
                auto val = evaluate(*val_x, *val_y, batch_size, 0);
                for (const auto& kv : val) {
                    hist["val_" + kv.first].push_back(kv.second);
                    logs["val_" + kv.first] = kv.second;
                }
            }

            if (verbose >= 1) {
                const double secs =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::ostringstream os;
                os << steps << "/" << steps << " - " << std::fixed << std::setprecision(2) << secs
                   << "s " << std::setprecision(0)
                   << (secs * 1000.0 / std::max(steps, 1)) << "ms/step";
                os << std::setprecision(4);
                append_logs(os, logs);
                std::string line = os.str();
                const size_t pad = line.size() < 120 ? 120 - line.size() : 0;
                std::cout << "\r" << line << std::string(pad, ' ') << "\n";
            }

            for (const auto& cb : callbacks) cb->on_epoch_end(epoch, logs, *this);
            if (stop_training) break;
        }

        for (const auto& cb : callbacks) cb->on_train_end(*this);
        return hist;
    }

    std::shared_ptr<torch::optim::Optimizer> torch_optimizer_;
    std::vector<torch::Tensor> params_;
    float applied_lr_ = -1.0f;

    torch::Tensor xbuf_, ybuf_;
    int x_row_ = 0, y_row_ = 0;
    bool y_sparse_ = false;
};

// ---------------------------------------------------------------------------
// Sequential
// ---------------------------------------------------------------------------
class Sequential : public BaseModel {
public:
    Sequential() = default;
    Sequential(std::initializer_list<LayerPtr> ls) {
        for (const auto& l : ls) add(l);
        ensure_built_from_input();
    }
    explicit Sequential(std::vector<LayerPtr> ls) {
        for (auto& l : ls) add(std::move(l));
        ensure_built_from_input();
    }

    void add(LayerPtr layer) {
        if (!layer) throw std::runtime_error("Sequential::add: null layer");
        detail::assign_unique_layer_name(layers, layer);
        layers.push_back(std::move(layer));
        built_ = false;
    }

    template <typename... Rest>
    void add(LayerPtr first, Rest... rest) {
        add(std::move(first));
        (void)std::initializer_list<int>{(add(std::move(rest)), 0)...};
    }

    void add(std::initializer_list<LayerPtr> ls) {
        for (const auto& l : ls) add(l);
        ensure_built_from_input();
    }

    void add(Sequential& sub) {
        sub.ensure_built_from_input();
        for (size_t i = 0; i < sub.layers.size(); ++i) {
            auto* inp = dynamic_cast<InputLayer*>(sub.layers[i].get());
            if (inp && !layers.empty()) continue;
            add(sub.layers[i]);
        }
    }

    // Functional API 调用：auto y = seq_model(x);
    SymbolicTensor operator()(const SymbolicTensor& x) const {
        SymbolicTensor cur = x;
        for (const auto& l : layers) {
            if (dynamic_cast<InputLayer*>(l.get())) continue;
            cur = LayerHandle(l)(cur);
        }
        return cur;
    }

    void build(const Shape& input_shape) override {
        kt::initialized();
        if (input_shape.empty())
            throw std::runtime_error("Sequential::build: input shape cannot be empty");
        if (layers.empty()) throw std::runtime_error("Sequential: the model has no layers yet");
        Shape cur = input_shape;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto* inp = dynamic_cast<InputLayer*>(layers[i].get());
            if (inp) {
                if (i != 0) throw std::runtime_error("the Input layer may only come first");
                inp->build(input_shape);
                cur = inp->output_shape();
                continue;
            }
            if (!layers[i]->built() || layers[i]->input_shape() != cur) {
                layers[i]->build(cur);
            }
            cur = layers[i]->output_shape();
        }
        input_shape_ = input_shape;
        output_shape_ = cur;
        built_ = true;
        collect_params();
        if (optimizer && !params_.empty()) {
            torch_optimizer_ = optimizer->create(params_);
            applied_lr_ = static_cast<float>(optimizer->learning_rate());
        }
    }

    void ensure_built_from_input() override {
        if (built_ || layers.empty()) return;
        if (auto* inp = dynamic_cast<InputLayer*>(layers[0].get())) {
            if (!inp->shape().empty()) build(inp->shape());
            return;
        }
        if (!layers[0]->declared_input_shape().empty()) {
            build(layers[0]->declared_input_shape());
        }
    }

    void ensure_built(const Tensor& x) override {
        if (built_) return;
        if (x.rank() < 2)
            throw std::runtime_error(
                "Sequential: input must have at least 2 dimensions (batch + features)");
        Shape in(x.shape.begin() + 1, x.shape.end());
        auto* inp = layers.empty() ? nullptr : dynamic_cast<InputLayer*>(layers[0].get());
        if (inp) {
            if (!inp->shape().empty() && inp->shape() != in)
                throw std::runtime_error("input shape mismatch: the model declares " +
                                         shape_to_string(inp->shape()) + ", the data is " +
                                         shape_to_string(in));
            build(inp->shape().empty() ? in : inp->shape());
        } else if (!layers.empty() && !layers[0]->declared_input_shape().empty()) {
            if (layers[0]->declared_input_shape() != in)
                throw std::runtime_error("input shape mismatch: layer declares " +
                                         shape_to_string(layers[0]->declared_input_shape()) +
                                         ", the data is " + shape_to_string(in));
            build(in);
        } else {
            build(in);
        }
    }

    torch::Tensor forward(torch::Tensor x, bool training) override {
        for (auto& l : layers) x = l->forward(std::move(x), training);
        return x;
    }

    void save_to(const std::string& path) const override { save(path); }

    void save(const std::string& path) const {
        if (!built_)
            throw std::runtime_error("save: the model is not built yet (run compile/fit/predict first)");
        std::ostringstream cfg;
        cfg << "keras-torch 1\n";
        cfg << "loss " << (loss_name.empty() ? std::string("sparse_categorical_crossentropy")
                                             : loss_name)
            << "\n";
        cfg << "from_logits " << (loss_from_logits_ ? "1" : "0") << "\n";
        cfg << "metrics";
        for (const auto& m : metric_names) cfg << " " << m;
        cfg << "\n";
        if (!input_shape_.empty()) cfg << "input_shape " << kt::shape_to_csv(input_shape_) << "\n";
        for (const auto& l : layers) {
            cfg << "layer " << l->type();
            for (const auto& t : l->cfg()) cfg << " " << t;
            cfg << "\n";
        }
        const std::string text = cfg.str();

        torch::serialize::OutputArchive ar;
        std::vector<uint8_t> bytes(text.begin(), text.end());
        ar.write("config", torch::from_blob(bytes.data(), {static_cast<int64_t>(bytes.size())},
                                            torch::TensorOptions().dtype(torch::kByte)).clone());
        for (size_t i = 0; i < layers.size(); ++i) {
            for (const auto& p : layers[i]->params()) {
                const std::string key = "L" + std::to_string(i) + "/" + p.name;
                ar.write(key, p.tensor.detach().cpu().contiguous());
            }
        }
        const std::filesystem::path fp(path);
        if (fp.has_parent_path() && !fp.parent_path().empty())
            std::filesystem::create_directories(fp.parent_path());
        ar.save_to(path);
    }

    static Sequential load(const std::string& path) {
        torch::serialize::InputArchive ar;
        ar.load_from(path);

        c10::IValue cfg_iv;
        if (!ar.try_read("config", cfg_iv))
            throw std::runtime_error("load: '" + path + "' has no config entry (not a keras-torch model?)");
        auto cfg_t = cfg_iv.toTensor().contiguous();
        const std::string text(reinterpret_cast<const char*>(cfg_t.data_ptr()),
                              static_cast<size_t>(cfg_t.numel()));

        Sequential m;
        Shape saved_input_shape;
        std::istringstream is(text);
        std::string line;
        if (!std::getline(is, line) || line.rfind("keras-torch", 0) != 0)
            throw std::runtime_error("load: '" + path + "' is not a keras-torch model");
        while (std::getline(is, line)) {
            if (line.empty()) continue;
            std::istringstream ls(line);
            std::string kind;
            ls >> kind;
            if (kind == "loss") {
                ls >> m.loss_name;
            } else if (kind == "from_logits") {
                int fl = 0;
                ls >> fl;
                m.loss_from_logits_ = (fl != 0);
            } else if (kind == "metrics") {
                std::string s;
                while (ls >> s) m.metric_names.push_back(s);
            } else if (kind == "input_shape") {
                std::string s;
                ls >> s;
                saved_input_shape = kt::shape_from_csv(s);
            } else if (kind == "layer") {
                std::string type;
                ls >> type;
                std::vector<std::string> toks;
                std::string tok;
                while (ls >> tok) toks.push_back(tok);
                LayerPtr l = layer_from_cfg(type, toks);
                if (!l) throw std::runtime_error("load: unknown layer type '" + type + "'");
                m.add(l);
            }
        }
        m.ensure_built_from_input();
        if (!m.built_ && !saved_input_shape.empty()) m.build(saved_input_shape);
        if (!m.built_)
            throw std::runtime_error("load: the saved model has no Input layer or input_shape; cannot rebuild it");

        for (size_t i = 0; i < m.layers.size(); ++i) {
            auto ps = m.layers[i]->params();
            for (auto& p : ps) {
                const std::string key = "L" + std::to_string(i) + "/" + p.name;
                c10::IValue iv;
                if (!ar.try_read(key, iv))
                    throw std::runtime_error("load: missing weight '" + key + "'");
                auto w = iv.toTensor();
                if (!w.sizes().equals(p.tensor.sizes()))
                    throw std::runtime_error("load: weight '" + key + "' shape mismatch " +
                                             std::to_string(w.numel()) + " vs " +
                                             std::to_string(p.tensor.numel()));
                torch::NoGradGuard ng;
                p.tensor.copy_(w.to(p.tensor.options()));
            }
        }
        return m;
    }
};

// ---------------------------------------------------------------------------
// Functional API：Model(inputs, outputs)（支持残差/跳跃连接/子模型组合）
// ---------------------------------------------------------------------------
class Model : public BaseModel {
public:
    Model() = default;
    Model(const SymbolicTensor& input, const SymbolicTensor& output)
        : Model(std::vector<SymbolicTensor>{input}, std::vector<SymbolicTensor>{output}) {}

    Model(std::vector<SymbolicTensor> inputs, std::vector<SymbolicTensor> outputs)
        : inputs_(std::move(inputs)), outputs_(std::move(outputs)) {
        if (inputs_.empty() || outputs_.empty())
            throw std::runtime_error("Model: inputs and outputs cannot be empty");
        std::map<const SymbolicNode*, int> visited;
        for (const auto& out : outputs_) topo_visit(out.node, visited);
        for (const auto& n : topo_nodes_) {
            detail::assign_unique_layer_name(layers, n->layer);
            layers.push_back(n->layer);
        }
        ensure_built_from_input();
    }

    void build(const Shape& input_shape) override {
        kt::initialized();
        if (inputs_.size() != 1)
            throw std::runtime_error("Model::build(Shape) only supports single-input models");
        std::map<const SymbolicNode*, Shape> shapes;
        shapes[inputs_[0].node.get()] = input_shape;
        for (const auto& n : topo_nodes_) {
            if (n->inputs.empty()) {
                auto* inp = dynamic_cast<InputLayer*>(n->layer.get());
                if (inp) inp->build(shapes[n.get()]);
                continue;
            }
            std::vector<Shape> in_shapes;
            in_shapes.reserve(n->inputs.size());
            for (const auto& in_sym : n->inputs) in_shapes.push_back(shapes.at(in_sym.node.get()));
            if (!n->layer->built() || (in_shapes.size() == 1 && n->layer->input_shape() != in_shapes[0])) {
                n->layer->build_multi(in_shapes);
            }
            shapes[n.get()] = n->layer->output_shape();
        }
        input_shape_ = input_shape;
        output_shape_ = shapes.at(outputs_[0].node.get());
        built_ = true;
        collect_params();
        if (optimizer && !params_.empty()) {
            torch_optimizer_ = optimizer->create(params_);
            applied_lr_ = static_cast<float>(optimizer->learning_rate());
        }
    }

    void ensure_built_from_input() override {
        if (built_ || inputs_.empty()) return;
        if (!inputs_[0].shape.empty()) build(inputs_[0].shape);
    }

    void ensure_built(const Tensor& x) override {
        if (built_) return;
        if (x.rank() < 2)
            throw std::runtime_error("Model: input must have at least 2 dimensions");
        Shape in(x.shape.begin() + 1, x.shape.end());
        if (!inputs_[0].shape.empty() && inputs_[0].shape != in)
            throw std::runtime_error("input shape mismatch: the model declares " +
                                     shape_to_string(inputs_[0].shape) + ", the data is " +
                                     shape_to_string(in));
        build(inputs_[0].shape.empty() ? in : inputs_[0].shape);
    }

    torch::Tensor forward(torch::Tensor x, bool training) override {
        if (inputs_.size() != 1 || outputs_.size() != 1)
            throw std::runtime_error("Model::forward expects single-input single-output model");
        std::map<const SymbolicNode*, torch::Tensor> vals;
        vals[inputs_[0].node.get()] = std::move(x);
        for (const auto& n : topo_nodes_) {
            if (n->inputs.empty()) continue;
            std::vector<torch::Tensor> xs;
            xs.reserve(n->inputs.size());
            for (const auto& in_sym : n->inputs) xs.push_back(vals.at(in_sym.node.get()));
            vals[n.get()] = n->layer->forward_multi(xs, training);
        }
        return vals.at(outputs_[0].node.get());
    }

    // 把已构造的 Functional Model 当作层继续拼接（例如 GAN 里调用 discriminator(img)）
    SymbolicTensor operator()(const SymbolicTensor& x) const {
        if (inputs_.size() != 1 || outputs_.size() != 1)
            throw std::runtime_error("Model::operator() only supports single-input single-output");
        std::map<const SymbolicNode*, SymbolicTensor> sym_map;
        sym_map[inputs_[0].node.get()] = x;
        for (const auto& n : topo_nodes_) {
            if (n->inputs.empty()) continue;
            std::vector<SymbolicTensor> xs;
            xs.reserve(n->inputs.size());
            for (const auto& in_sym : n->inputs) xs.push_back(sym_map.at(in_sym.node.get()));
            sym_map[n.get()] = LayerHandle(n->layer)(xs);
        }
        return sym_map.at(outputs_[0].node.get());
    }

private:
    void topo_visit(const std::shared_ptr<SymbolicNode>& node,
                    std::map<const SymbolicNode*, int>& state) {
        if (!node) return;
        const int st = state[node.get()];
        if (st == 2) return;
        if (st == 1) throw std::runtime_error("Model: cycle detected in computation graph");
        state[node.get()] = 1;
        for (const auto& in_sym : node->inputs) topo_visit(in_sym.node, state);
        state[node.get()] = 2;
        topo_nodes_.push_back(node);
    }

    std::vector<SymbolicTensor> inputs_;
    std::vector<SymbolicTensor> outputs_;
    std::vector<std::shared_ptr<SymbolicNode>> topo_nodes_;
};

}  // namespace keras
