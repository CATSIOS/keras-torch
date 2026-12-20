// ============================================================================
//  keras-torch : tests/bench_step.cpp
//
//  纯性能基准：网络结构和验收用例完全一致，batch 固定 128，
//  直接跑 fit()，用“整个 epoch 的墙钟时间 / step 数”得到 ms/step ——
//  和 keras-cpp 的 268ms/step 是同一口径（同样的训练循环，含指标、含进度条）。
//
//  用法：bench_step.exe [steps] [batch] [threads]
//        默认 469 步（=60000/128），batch 128，线程数用默认值
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <keras/keras.hpp>

using namespace keras;

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::atoi(argv[1]) : 469;
    const int batch = argc > 2 ? std::atoi(argv[2]) : 128;
    const int threads = argc > 3 ? std::atoi(argv[3]) : -1;
    if (threads > 0) keras::set_num_threads(threads);

    const int n = steps * batch;

    random::set_seed(2024);
    Tensor x = random::uniform({n, 28, 28, 1}, 0.0f, 1.0f);
    Tensor y({n});
    for (int i = 0; i < n; ++i) y[i] = static_cast<float>(i % 10);

    Sequential model;
    model.add(Input({28, 28, 1}));
    model.add(Conv2D(32, {3, 3}, {1, 1}, "same", "relu"));
    model.add(Conv2D(64, {3, 3}, {1, 1}, "same", "relu"));
    model.add(MaxPooling2D({2, 2}));
    model.add(Dropout(0.25f));
    model.add(Flatten());
    model.add(Dense(128, "relu"));
    model.add(BatchNormalization());
    model.add(Dropout(0.5f));
    model.add(Dense(10, "softmax"));
    model.compile("adam", "sparse_categorical_crossentropy", {"accuracy"});

    std::cout << "threads=" << keras::num_threads() << "  batch=" << batch << "  steps/epoch=" << steps
              << "\n";

    // epoch 1 顺带热身（oneDNN 的 primitive cache、内存池）
    for (int epoch = 1; epoch <= 3; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
        model.fit(x, y, 1, batch, 0);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "epoch " << epoch << ": " << secs << " s  ->  "
                  << (secs * 1000.0 / std::max(steps, 1)) << " ms/step\n";
    }
    return 0;
}
