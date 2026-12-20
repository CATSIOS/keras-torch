// ============================================================================
//  keras-torch : tests/test_user.cpp
//
//  **这段就是验收用的“用户代码”，一字未改**（只有 kDataDir 指向本机的 MNIST，
//   epochs 按任务要求 = 3）。它同时也是最好的“API 就是 keras-cpp”证明：
//   keras-cpp 那边能编译的同一份源码，这里只换了 -I 路径。
// ============================================================================
#include <keras/keras.hpp>          // 指向 keras-torch/include
#include <iostream>

using namespace std;
using namespace keras;

static const char* kDataDir =
    "C:/Users/57615/Documents/deepseek-harness/default-workspace/keras-cpp/data/mnist";

int main() {
    Tensor x = imp(string(kDataDir) + "/train-images-idx3-ubyte");
    Tensor y = imp(string(kDataDir) + "/train-labels-idx1-ubyte");
    Tensor xv = imp(string(kDataDir) + "/t10k-images-idx3-ubyte");
    Tensor yv = imp(string(kDataDir) + "/t10k-labels-idx1-ubyte");
    x = x.reshaped({60000, 28, 28, 1});
    xv = xv.reshaped({10000, 28, 28, 1});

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
    History hist = model.fit(x, y, 3, 128, 1, xv, yv, BestModel("best.kmodel"));
    for (float v : hist["val_accuracy"]) cout << v << " ";
    cout << "\n";
    model.evaluate(xv, yv);
    model.save("m.kmodel");
    Sequential m2 = Sequential::load("m.kmodel");
    Tensor p = m2.predict(xv, 128, 0);
    cout << "predicted: " << shape_to_string(p.shape) << "\n";
    return 0;
}
