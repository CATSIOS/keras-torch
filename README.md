# keras-torch —— keras-cpp 的 LibTorch 后端（用户代码一行不改）

`keras-torch` 是一份 **drop-in 替代实现**：接口、语义、打印格式都和
[`keras-cpp`](../keras-cpp) 一致，网络层/优化器/训练循环换成 **LibTorch（libtorch C++，
CPU 版）** + autograd。

验收用的那段用户代码（`tests/test_user.cpp`）**一字未改**，只是把 `-I` 从
`keras-cpp/include` 换成 `keras-torch/include`，就能编译、能跑、还快 3 倍左右。

```
keras-cpp  268 ms/step   （老实现，手写 im2col + AVX2 内核）
keras-torch  ~85 ms/step （本实现，oneDNN 通道后置卷积 + autograd）
Keras(TF)    91 ms/step   （参照）
```

---

## 1. 三步用起来

### 第 1 步：改 include 路径

```cpp
#include <keras/keras.hpp>   // 以前指向 keras-cpp/include，现在指向 keras-torch/include
```

用户代码其它地方**不用改**。`using namespace keras;`、`Tensor`、`imp`、`Sequential`、
`Conv2D`、`BestModel`、`History` …… 名字和语义都没变。

### 第 2 步：加 `-I`（两个）

```
-I <keras-torch>\include        ← 新的网络层实现（必须放前面）
-I <keras-cpp>\include          ← 复用它的 tensor/npy/io/datasets/initializers
-I C:\libtorch\include
-I C:\libtorch\include\torch\csrc\api\include
```

> `keras-torch/include` 必须排在 `keras-cpp/include` **前面**，否则
> `<keras/keras.hpp>` 会命中 keras-cpp 的那一份（两者的 `Layer`/`Sequential` 完全不同）。

### 第 3 步：链接 libtorch

```
/MD /EHsc /std:c++20 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX
/link /LIBPATH:C:\libtorch\lib torch.lib torch_cpu.lib c10.lib
```

**注意 `/std:c++20`**：libtorch 2.13 的头文件用了 C++20 语法（指定初始化器、
位域默认成员初始化器），`/std:c++17` 会直接报 `C7555`。keras-cpp 自己用 C++17 编译没问题，
两边可以共存。

### 完整的一行命令（实测可用）

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
cl /nologo /EHsc /std:c++20 /O2 /MD /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX ^
   /I <keras-torch>\include /I <keras-cpp>\include ^
   /I C:\libtorch\include /I C:\libtorch\include\torch\csrc\api\include ^
   my_mnist.cpp /Fe:my_mnist.exe ^
   /link /LIBPATH:C:\libtorch\lib torch.lib torch_cpu.lib c10.lib
```

运行前把 `C:\libtorch\lib` 加进 `PATH`（需要 `torch_cpu.dll`、`c10.dll`、`torch.dll`）：

```bat
set PATH=C:\libtorch\lib;%PATH%
my_mnist.exe
```

### CMake

```bat
cmake -S . -B build-cmake -DCMAKE_PREFIX_PATH="C:/libtorch" ^
      -DKERAS_CPP_INCLUDE="C:/.../keras-cpp/include"
cmake --build build-cmake --config Release
```

### 一键脚本

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1              # 编译 + 跑全部测试
powershell -ExecutionPolicy Bypass -File build.ps1 -SkipUser    # 跳过 3 轮 MNIST（省时间）
powershell -ExecutionPolicy Bypass -File build.ps1 -Bench       # 额外跑 ms/step 基准
```

---

## 2. 目录结构

```
keras-torch/
├── include/keras/
│   ├── keras.hpp            ← 总入口（用户只 include 这个）
│   ├── torch_backend.hpp    ← 线程/初始化、keras::Tensor ↔ torch::Tensor 转换
│   ├── activations.hpp      ← 激活函数名 -> torch 算子
│   ├── losses.hpp           ← 损失函数（含名字校验）
│   ├── metrics.hpp          ← 指标
│   ├── layers.hpp           ← 所有层 + 工厂函数 + 配置序列化
│   ├── optimizers.hpp       ← Adam/SGD/RMSprop/Adagrad 描述对象
│   ├── callbacks.hpp        ← TrainableModel / Callback / BestModel / EarlyStop ...
│   └── model.hpp            ← Sequential / History / fit / evaluate / predict / save / load
├── tests/
│   ├── test_user.cpp        ← 验收用例（用户代码原样）
│   ├── test_api.cpp         ← imp / save-load / BestModel / History 的自动化检查
│   ├── gen_ref.cpp          ← keras-cpp 侧：生成对拍用的权重与输出（.npy）
│   ├── test_parity.cpp      ← keras-torch 侧：逐层对拍，相对误差 < 1e-5
│   ├── parity_spec.h        ← 两侧共用的固定规格
│   └── bench_step.cpp       ← ms/step 基准
├── CMakeLists.txt
├── build.ps1
├── README.md                ← 本文
└── REPORT.md                ← 实测报告（编译命令、训练日志、对比表、对拍误差）
```

**数据层没有重写**：`imp()` / `imp_all()` / `.npy` / `load_idx_*` / `mnist()` /
`StandardScaler` / `to_categorical` / `glorot_uniform` 等全部来自 keras-cpp
（`-I keras-cpp/include`）。连初始化的随机数都是同一个引擎（`keras::random`），
所以 `random::set_seed(n)` 之后两边的权重初值一模一样。

---

## 3. API 覆盖

| 分类 | 支持 |
|---|---|
| 张量 | `Tensor`、`Shape`、`shape_to_string`、`random::uniform/normal/set_seed/permutation`、`operator()(...)`、`reshaped`、`reshape`、`slice_rows`、`ptr`、`size`、`rank`、`dim` |
| 数据 | `imp`、`imp_all`、`load_npy`/`save_npy`、`mnist()`、`fashion_mnist()`、`utils::StandardScaler`、`utils::to_categorical` |
| 层 | `Input`、`Dense`、`Conv2D`、`MaxPooling2D`、`AveragePooling2D`、`GlobalAveragePooling2D`、`GlobalMaxPooling2D`、`Flatten`、`Dropout`、`BatchNormalization`、`Activation`、`Reshape`、`LeakyReLU`、`ELU`、`Softmax`、`LSTM` |
| 模型 | `Sequential()`、`Sequential({...})`、`add(LayerPtr)` / `add(a, b, c)` / `add({...})`、`build`、`summary`、`count_params`、`compile`、`fit`（含验证集/回调/`validation_split`）、`evaluate`、`predict`、`predict_classes`、`train_on_batch`、`get_weights`/`set_weights`、`save`、`Sequential::load` |
| 优化器 | 字符串 `"adam"` / `"sgd"` / `"rmsprop"` / `"adagrad"`；对象 `Adam(lr)` / `SGD(lr, momentum)` / `RMSprop(lr, rho)` / `Adagrad(lr)` |
| 损失 | `mse`、`mae`、`huber`、`log_cosh`、`binary_crossentropy`、`categorical_crossentropy`、`sparse_categorical_crossentropy`（别名与 keras-cpp 一致） |
| 指标 | `accuracy`、`categorical_accuracy`、`sparse_categorical_accuracy`、`mae`、`mse` |
| 回调 | `BestModel`、`EarlyStop`、`EarlyStopping`、`ModelCheckpoint`、`CSVLogger`、`LambdaCallback`、`ReduceLROnPlateau` |
| History | `hist["val_accuracy"]`、`hist.has(...)`、`hist.last(...)`、`hist.print()` |
| 其它 | `enable_utf8_console()`、`set_num_threads(n)`、`num_threads()`、`KERAS_TORCH_VERSION` |

---

## 4. 实现要点（想改源码的人看这里）

### 4.1 布局：NHWC ↔ channels_last，**零拷贝**

keras-cpp 的张量是 NHWC `(N,H,W,C)` 连续内存，LibTorch 的卷积要 `(N,C,H,W)`。
转换方式不是 `permute().contiguous()` 那种逐元素搬运，而是：

```cpp
torch::from_blob(ptr, {N, C, H, W}, {H*W*C, 1, W*C, C}, f32());  // 显式 strides
```

内存一个字节都没动 —— NHWC 的连续布局**正好就是** channels_last 的 `(N,C,H,W)`。
好处有三个：

1. **不用拷**：4 维输入直接就是视图；
2. **oneDNN 对 NHWC 有专门优化**：实测 channels_last 80~90 ms/step，NCHW 115~120 ms/step；
3. **Flatten 变成 view**：channels_last → `permute({0,2,3,1})` 之后就是 NHWC 连续内存，
   `reshape` 不搬数据，而且**压平顺序和 keras-cpp 完全一致**（所以 Dense 的权重能直接对拍）。

训练时每个 batch 只做一次 `memcpy`：把打乱后的样本行直接拷进一块复用的
channels_last 缓冲区（`(batch, C, H, W)` 的 `data_ptr` 就是 NHWC 顺序），
然后 `narrow(0,0,count)` 出一个视图喂给网络。469 个 step 总共只搬 ~47 MB。

### 4.2 反向传播：全交给 autograd

`include/keras/` 里没有一行手写梯度。层的 `forward` 就是 torch 算子，
`fit` 里是标准的三步：`zero_grad()` → `loss.backward()` → `optimizer->step()`。

唯一手写"公式"的是 `BatchNormalization`：`torch::nn::BatchNorm*` 的 running_var
用无偏估计（除以 N-1），Keras 用有偏估计（除以 N），为了数值/语义对齐，
BN 的前向用算子自己拼（`mean` / `var` / `rsqrt` / 广播），梯度仍然由 autograd 求。

### 4.3 训练循环

```
for epoch:
    打乱下标 (keras::random::permutation，种子和 keras-cpp 同一套)
    for batch:
        memcpy 组装 batch -> forward -> loss -> backward -> step
        指标（accuracy 等）在 no_grad 下算一次
        进度条（格式与 keras-cpp 相同）
    epoch 结束：loss / 指标 / 验证集指标 -> History
    回调 on_epoch_end（BestModel 就在这里存盘）
```

打印格式照抄 keras-cpp：

```
Epoch 1/3
28/469 [==>...........................] - 2s 85ms/step - loss: 0.8321 - accuracy: 0.9123
...
469/469 - 42.11s 89ms/step - loss: 0.1234 - accuracy: 0.9631 - val_loss: 0.0801 - val_accuracy: 0.9756
```

### 4.4 save / load

一个文件（torch 的 zip 归档），里面两部分：

```
"config"      : uint8 张量，内容是文本：
                  keras-torch 1
                  loss sparse_categorical_crossentropy
                  metrics accuracy
                  layer Input shape=28,28,1
                  layer Conv2D filters=32 kernel=3,3 strides=1,1 padding=same activation=relu use_bias=1
                  ...
"L<i>/<name>" : 每层每个参数（kernel / bias / gamma / beta / moving_mean / moving_var）
```

结构是**自己的文本格式**（不是 torch 的模块树），所以：

* 读盘时按 `layer_from_cfg` 重建层，不依赖 libtorch 的版本/序列化内部结构；
* 不兼容 keras-cpp 的 `.kmodel`（要互通请走 `.npy` 权重对拍，见 `tests/gen_ref.cpp`）。

### 4.5 线程数

默认 `min(hc, 4)`（`hc` 是逻辑核数）。这一条来自实测：这台 i5-12500H 是 4P+8E 的
混合架构，**4 个线程（只压 P 核）最快**：

| 线程数 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|
| ms/step（同一网络） | **~81** | ~95 | ~93 | ~150（被调度到 E 核，抖动大） |

想改：`keras::set_num_threads(8)`，或者环境变量 `KERAS_TORCH_THREADS=8`。

---

## 5. 测试与基准

```powershell
# 全量（编译 5 个程序 + 跑 4 个测试）
powershell -ExecutionPolicy Bypass -File build.ps1

# 只跑对拍（先要 gen_ref 生成 .npy）
cd build
.\gen_ref.exe        # keras-cpp 侧：固定权重 -> conv_out.npy / dense_out.npy / ...
.\test_parity.exe    # keras-torch 侧：同样权重 -> 比相对误差
```

`test_parity` 的输出（实测）：

```
[ OK ] Conv2D(same, relu)          max_abs=9.54e-07  rel=1.77e-07
[ OK ] Dense(relu)                 max_abs=1.19e-07  rel=6.67e-08
[ OK ] MaxPooling2D(2x2)           max_abs=0         rel=0
[ OK ] BatchNormalization(eval)    max_abs=0         rel=0
[ OK ] Conv2D->Flatten->Dense      max_abs=1.76e-06  rel=3.75e-07
PARITY OK
```

---

## 6. 和 keras-cpp 的差异（有意为之 / 已知限制）

| 项 | 说明 |
|---|---|
| `.kmodel` 格式 | 不兼容。keras-torch 存的是"文本结构 + torch 张量"的 zip；权重互通请用 `.npy` |
| `LSTM` 的 `activation` / `recurrent_activation` | 只做签名兼容：内部是 `torch::nn::LSTM`，激活固定 tanh/sigmoid（门顺序 i,f,g,o 与 Keras 相同） |
| `AveragePooling2D(padding="same")` | 用零填充 + 平均（Keras 语义是"只算有效元素"），`valid` 完全一致 |
| `BatchNormalization` 的 running_var | 按 Keras 用有偏方差更新（`torch::nn::BatchNorm*` 用无偏，差 1/N） |
| `mask`（变长序列） | keras-cpp 的 `Tensor::mask` 字段还在（复用它的 tensor.hpp），但 keras-torch 的层不消费它 |
| 性能 | 只跑 CPU；LibTorch 有 CUDA 版时把 `-DCUDA` 之类搬过去也能用，但本实现只测了 CPU |

---

## 7. 实测数据

见 [`REPORT.md`](REPORT.md)：编译命令行、3 轮训练日志、ms/step 对比表、对拍误差、
以及"为什么能快 3 倍"的拆解。
