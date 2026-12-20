// ============================================================================
//  keras-torch : callbacks.hpp
//
//  回调与 TrainableModel 抽象面（和 keras-cpp 同名同语义，只是内部换成 torch）。
//  想用一行搞定时调 BestModel(...) / EarlyStop(...)：
//      model.fit(x, y, 10, 128, 1, xv, yv, BestModel("best.kmodel"));
//  想精细控制就自己 new 一个 EarlyStopping / ModelCheckpoint / CSVLogger。
// ============================================================================
#pragma once

#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "torch_backend.hpp"
#include "metrics.hpp"
#include "optimizers.hpp"

namespace keras {

namespace detail {
inline bool resolve_mode_min(const std::string& monitor, const std::string& mode) {
    const std::string m = kt::norm_name(mode);
    if (m == "min") return true;
    if (m == "max") return false;
    return !kt::metric_higher_is_better(monitor);
}
}  // namespace detail

// ---------------------------------------------------------------------------
// 模型对回调暴露的最小公共面
// ---------------------------------------------------------------------------
class TrainableModel {
public:
    virtual ~TrainableModel() = default;
    virtual void stop_now() = 0;                                  // 请求提前结束训练
    virtual void save_to(const std::string& path) const = 0;       // 存模型
    virtual std::vector<Tensor> weights_snapshot() const = 0;      // 取全部权重
    virtual void restore_weights(const std::vector<Tensor>& ws) = 0;  // 灌回权重
    virtual std::shared_ptr<Optimizer> current_optimizer() const = 0;  // 改学习率用
};

// ---------------------------------------------------------------------------
// 回调基类
// ---------------------------------------------------------------------------
class Callback {
public:
    virtual ~Callback() = default;
    virtual void on_train_begin(TrainableModel&) {}
    virtual void on_train_end(TrainableModel&) {}
    virtual void on_epoch_begin(int /*epoch*/, TrainableModel&) {}
    virtual void on_epoch_end(int /*epoch*/, const std::map<std::string, float>& /*logs*/,
                              TrainableModel&) {}
    virtual void on_batch_end(int /*batch*/, const std::map<std::string, float>& /*logs*/,
                              TrainableModel&) {}
};

using CallbackPtr = std::shared_ptr<Callback>;

// ---------------------------------------------------------------------------
// EarlyStopping：监控指标不再提升就停，可选择性回滚到最好的权重
// ---------------------------------------------------------------------------
struct EarlyStoppingOptions {
    std::string monitor = "val_loss";
    float min_delta = 0.0f;
    int patience = 0;
    int verbose = 0;
    std::string mode = "auto";
    bool restore_best_weights = false;
    int start_from_epoch = 0;
};

class EarlyStopping : public Callback {
public:
    EarlyStopping(std::string monitor = "val_loss", int patience = 3, float min_delta = 0.0f,
                  bool mode_min = true, bool restore_best_weights = false)
        : monitor_(std::move(monitor)),
          patience_(patience),
          min_delta_(min_delta),
          mode_min_(mode_min),
          restore_(restore_best_weights) {}

    EarlyStopping(const EarlyStoppingOptions& opts)
        : monitor_(opts.monitor),
          patience_(opts.patience),
          min_delta_(opts.min_delta),
          mode_min_(detail::resolve_mode_min(opts.monitor, opts.mode)),
          restore_(opts.restore_best_weights),
          verbose_(opts.verbose),
          start_from_epoch_(opts.start_from_epoch) {}

    operator CallbackPtr() const { return std::make_shared<EarlyStopping>(*this); }

    void on_train_begin(TrainableModel& model) override {
        best_ = mode_min_ ? std::numeric_limits<float>::infinity()
                          : -std::numeric_limits<float>::infinity();
        wait_ = 0;
        best_weights_.clear();
        (void)model;
    }

    void on_epoch_end(int epoch, const std::map<std::string, float>& logs,
                      TrainableModel& model) override {
        if (epoch < start_from_epoch_) return;
        auto it = logs.find(monitor_);
        if (it == logs.end()) return;
        const float v = it->second;
        const bool improved = mode_min_ ? (v < best_ - min_delta_) : (v > best_ + min_delta_);
        if (improved) {
            best_ = v;
            wait_ = 0;
            if (restore_) best_weights_ = model.weights_snapshot();
        } else if (++wait_ > patience_) {
            model.stop_now();
            if (verbose_ >= 0) {
                std::cout << "\nEarlyStopping: " << monitor_ << " did not improve for " << wait_
                          << " epochs, stopping training\n";
            }
            if (restore_ && !best_weights_.empty()) {
                model.restore_weights(best_weights_);
                if (verbose_ >= 0) {
                    std::cout << "restored the best weights (" << monitor_ << " = " << best_
                              << ")\n";
                }
            }
        }
    }

private:
    std::string monitor_;
    int patience_;
    float min_delta_;
    bool mode_min_;
    bool restore_;
    int verbose_ = 1;
    int start_from_epoch_ = 0;
    float best_ = 0.0f;
    int wait_ = 0;
    std::vector<Tensor> best_weights_;
};

// ---------------------------------------------------------------------------
// ModelCheckpoint：按监控指标存盘
// ---------------------------------------------------------------------------
struct ModelCheckpointOptions {
    std::string filepath;
    std::string monitor = "val_loss";
    int verbose = 0;
    bool save_best_only = false;
    std::string mode = "auto";
};

class ModelCheckpoint : public Callback {
public:
    ModelCheckpoint(std::string filepath, std::string monitor = "val_loss",
                    bool save_best_only = true, bool mode_min = true, int verbose = 1)
        : filepath_(std::move(filepath)),
          monitor_(std::move(monitor)),
          save_best_only_(save_best_only),
          mode_min_(mode_min),
          verbose_(verbose) {}

    ModelCheckpoint(const ModelCheckpointOptions& opts)
        : filepath_(opts.filepath),
          monitor_(opts.monitor),
          save_best_only_(opts.save_best_only),
          mode_min_(detail::resolve_mode_min(opts.monitor, opts.mode)),
          verbose_(opts.verbose) {}

    ModelCheckpoint(std::string filepath, const ModelCheckpointOptions& opts)
        : filepath_(std::move(filepath)),
          monitor_(opts.monitor),
          save_best_only_(opts.save_best_only),
          mode_min_(detail::resolve_mode_min(opts.monitor, opts.mode)),
          verbose_(opts.verbose) {}

    operator CallbackPtr() const { return std::make_shared<ModelCheckpoint>(*this); }

    void on_train_begin(TrainableModel&) override {
        best_ = mode_min_ ? std::numeric_limits<float>::infinity()
                          : -std::numeric_limits<float>::infinity();
    }

    void on_epoch_end(int epoch, const std::map<std::string, float>& logs,
                      TrainableModel& model) override {
        auto it = logs.find(monitor_);
        const float v = it == logs.end() ? 0.0f : it->second;
        const bool improved = mode_min_ ? (v < best_) : (v > best_);
        if (!save_best_only_ || improved) {
            if (improved) best_ = v;
            model.save_to(filepath_);
            if (verbose_ >= 1)
                std::cout << "Epoch " << (epoch + 1) << ": model saved to " << filepath_ << "\n";
        }
    }

private:
    std::string filepath_, monitor_;
    bool save_best_only_, mode_min_;
    int verbose_;
    float best_ = 0.0f;
};

// ---------------------------------------------------------------------------
// CSVLogger
// ---------------------------------------------------------------------------
class CSVLogger : public Callback {
public:
    explicit CSVLogger(std::string filename) : filename_(std::move(filename)) {}
    ~CSVLogger() override {
        if (ofs_.is_open()) ofs_.close();
    }
    operator CallbackPtr() const { return std::make_shared<CSVLogger>(filename_); }

    void on_train_begin(TrainableModel&) override {
        ofs_.open(filename_, std::ios::out | std::ios::trunc);
        header_written_ = false;
        epoch_counter_ = 0;
    }
    void on_epoch_end(int, const std::map<std::string, float>& logs, TrainableModel&) override {
        if (!ofs_) return;
        if (!header_written_) {
            ofs_ << "epoch";
            for (const auto& kv : logs) ofs_ << "," << kv.first;
            ofs_ << "\n";
            header_written_ = true;
        }
        ofs_ << epoch_counter_++;
        for (const auto& kv : logs) ofs_ << "," << kv.second;
        ofs_ << "\n";
        ofs_.flush();
    }

private:
    std::string filename_;
    std::ofstream ofs_;
    bool header_written_ = false;
    int epoch_counter_ = 0;
};

// ---------------------------------------------------------------------------
// LambdaCallback
// ---------------------------------------------------------------------------
class LambdaCallback : public Callback {
public:
    std::function<void(int, const std::map<std::string, float>&, TrainableModel&)> on_epoch_end_fn;
    std::function<void(TrainableModel&)> on_train_end_fn;

    explicit LambdaCallback(
        std::function<void(int, const std::map<std::string, float>&, TrainableModel&)> fn)
        : on_epoch_end_fn(std::move(fn)) {}
    operator CallbackPtr() const { return std::make_shared<LambdaCallback>(*this); }

    void on_epoch_end(int epoch, const std::map<std::string, float>& logs,
                      TrainableModel& model) override {
        if (on_epoch_end_fn) on_epoch_end_fn(epoch, logs, model);
    }
    void on_train_end(TrainableModel& model) override {
        if (on_train_end_fn) on_train_end_fn(model);
    }
};

// ---------------------------------------------------------------------------
// ReduceLROnPlateau：指标停滞就把学习率乘 factor
// ---------------------------------------------------------------------------
struct ReduceLROnPlateauOptions {
    std::string monitor = "val_loss";
    float factor = 0.1f;
    int patience = 10;
    int verbose = 0;
    std::string mode = "auto";
    float min_delta = 1e-4f;
    float min_lr = 0.0f;
};

class ReduceLROnPlateau : public Callback {
public:
    ReduceLROnPlateau(std::string monitor = "val_loss", float factor = 0.5f, int patience = 2,
                      float min_lr = 1e-6f, bool mode_min = true)
        : monitor_(std::move(monitor)),
          factor_(factor),
          patience_(patience),
          min_lr_(min_lr),
          mode_min_(mode_min) {}

    ReduceLROnPlateau(const ReduceLROnPlateauOptions& opts)
        : monitor_(opts.monitor),
          factor_(opts.factor),
          patience_(opts.patience),
          min_lr_(opts.min_lr),
          mode_min_(detail::resolve_mode_min(opts.monitor, opts.mode)),
          min_delta_(opts.min_delta) {}

    operator CallbackPtr() const { return std::make_shared<ReduceLROnPlateau>(*this); }

    void on_train_begin(TrainableModel&) override {
        best_ = mode_min_ ? std::numeric_limits<float>::infinity()
                          : -std::numeric_limits<float>::infinity();
        wait_ = 0;
    }

    void on_epoch_end(int, const std::map<std::string, float>& logs,
                      TrainableModel& model) override {
        auto it = logs.find(monitor_);
        if (it == logs.end() || !model.current_optimizer()) return;
        const float v = it->second;
        const bool improved = mode_min_ ? (v < best_ - min_delta_) : (v > best_ + min_delta_);
        if (improved) {
            best_ = v;
            wait_ = 0;
            return;
        }
        if (++wait_ < patience_) return;
        wait_ = 0;
        const float lr = model.current_optimizer()->learning_rate();
        const float new_lr = std::max(lr * factor_, min_lr_);
        if (new_lr < lr) {
            model.current_optimizer()->set_learning_rate(new_lr);
            std::cout << "ReduceLROnPlateau: learning rate adjusted to " << new_lr << "\n";
        }
    }

private:
    std::string monitor_;
    float factor_;
    int patience_;
    float min_lr_;
    bool mode_min_;
    float best_ = 0.0f;
    int wait_ = 0;
    float min_delta_ = 0.0f;
};

// ---------------------------------------------------------------------------
// 一行搞定：存最优 + 早停
// ---------------------------------------------------------------------------
inline std::vector<CallbackPtr> BestModel(const std::string& path,
                                          const std::string& monitor = "val_loss",
                                          int patience = 10) {
    std::vector<CallbackPtr> cbs;
    const bool higher_is_better = kt::metric_higher_is_better(monitor);
    cbs.push_back(std::make_shared<ModelCheckpoint>(path, monitor, true, !higher_is_better, 1));
    // 只有验证集指标才谈得上早停
    if (monitor.rfind("val_", 0) == 0 && patience > 0)
        cbs.push_back(
            std::make_shared<EarlyStopping>(monitor, patience, 0.0f, !higher_is_better, true));
    return cbs;
}

// 只要早停、不要存盘
inline std::vector<CallbackPtr> EarlyStop(int patience = 10,
                                          const std::string& monitor = "val_loss") {
    const bool higher = kt::metric_higher_is_better(monitor);
    return {std::make_shared<EarlyStopping>(monitor, patience, 0.0f, !higher, true)};
}

}  // namespace keras
