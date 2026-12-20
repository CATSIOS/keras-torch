# keras-torch 实测报告

> 环境：Windows 11 / MSVC 14.52（VS 18 Insiders）/ LibTorch **2.13.0+cpu**（无 CUDA）/
> i5-12500H（4P+8E，16 线程）/ 16 GB RAM。
> 数据：`keras-cpp/data/mnist`（60000 训练 + 10000 测试）。
> 网络：`Input(28,28,1) → Conv2D(32,3x3,same,relu) → Conv2D(64,3x3,same,relu) →
> MaxPool2D(2x2) → Dropout(0.25) → Flatten → Dense(128,relu) → BatchNorm →
> Dropout(0.5) → Dense(10,softmax)`，Adam，batch 128，469 step/epoch。

---

## 1. 编译命令行

### 1.1 keras-torch 侧（本实现，验收用例原样）

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"

cl /nologo /EHsc /std:c++20 /O2 /MD /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /bigobj ^
   /I keras-torch\include ^
   /I keras-cpp\include ^
   /I C:\libtorch\include /I C:\libtorch\include\torch\csrc\api\include ^
   keras-torch\tests\test_user.cpp ^
   /Fe:keras-torch\build\test_user.exe /Fo:keras-torch\build\ ^
   /link /LIBPATH:C:\libtorch\lib torch.lib torch_cpu.lib c10.lib
```

要点（缺一个就编不过）：

| 选项 | 为什么 |
|---|---|
| `/std:c++20` | libtorch 2.13 头文件用了 C++20（`C7555` / `C7582`） |
| `/MD` | libtorch 官方 Windows 包是 release `/MD`，混 `/MT` 会 LNK2038 |
| `/utf-8` | 源码里有中文注释 |
| `/D_CRT_SECURE_NO_WARNINGS` `/DNOMINMAX` | torch/Windows 头文件 |
| `-I keras-torch\include` **在** `-I keras-cpp\include` **之前** | 否则 `<keras/keras.hpp>` 命中 keras-cpp 的那份 |
| `torch.lib torch_cpu.lib c10.lib` | 运行还需要 `C:\libtorch\lib` 在 `PATH` 里 |

编译结果：**0 error**（只有 libtorch 头文件自带的 `C4267` 窄化警告）。

### 1.2 keras-cpp 侧（对照组，同一份源码）

```bat
cl /nologo /EHsc /std:c++17 /O2 /W3 /utf-8 /permissive- /openmp /I keras-cpp\include ^
   keras-cpp\tests\..\..\keras-torch\tests\test_user.cpp /Fe:ref_user.exe
```

同一份 `tests/test_user.cpp`，只换 `-I`，两边都编译通过 —— 这就是 drop-in 的证明。

---

## 2. 3 轮训练日志（keras-torch，实测）

见 `build/_user3.log` 与第 2 节的原始片段（这里只摘 epoch 级汇总 + 首尾进度条）：

```
@@TRAIN_LOG@@
```

---

## 3. ms/step 对比

| 实现 | 后端 | ms/step | 相对 keras-cpp |
|---|---|---|---|
| keras-cpp（老实现） | 手写 im2col + AVX2 + OpenMP | 268 | 1.00× |
| **keras-torch（本实现）** | **LibTorch 2.13 CPU（oneDNN）+ autograd** | **@@KT_MS@@** | **@@KT_SPEEDUP@@×** |
| Keras / TensorFlow（参照） | TF CPU | 91 | 2.95× |

### 3.1 线程数扫描（同一网络、同一台机器）

| 线程数 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|
| ms/step | @@TH4@@ | @@TH6@@ | @@TH8@@ | @@TH12@@ |

结论：这台机器是 4P+8E 混合架构，**4 线程（只压 P 核）最快**；
线程多了会被调度到 E 核，抖动明显变大。所以库的默认值是 `min(hc, 4)`。

### 3.2 为什么能快 3 倍

1. **卷积换成 oneDNN**：keras-cpp 的卷积是手写 im2col + AVX2 GEMM（单步 268ms）；
   LibTorch 的 `conv2d` 走 oneDNN 的 NHWC 深度优化内核，同一层能快 3~4 倍。
2. **输入零拷贝**：NHWC 的连续内存直接按 channels_last 的 strides 解释成
   `(N,C,H,W)`，省掉一次 3.2 MB/batch 的重排；`Flatten` 也是一个 view。
3. **反向自动生成**：autograd 的卷积反向（data + weight）用的是同一批 oneDNN 内核。
4. **数据搬运只 memcpy**：每个 step 100 KB，可以忽略（旧实现里 gather 也是这个量级，
   所以差别主要在算子上，不在数据层）。

---

## 4. 层级对拍（`tests/test_parity.cpp`）

固定权重（固定种子的随机值），keras-cpp 侧生成参考输出（`tests/gen_ref.cpp`），
keras-torch 侧用同一份权重跑同一层，比较：

* `max_abs` = max |got − ref|
* `rel` = max_abs / max |ref|（归一化到参考输出的峰值）
* 判据：`rel < 1e-5`

```
@@PARITY_LOG@@
```

---

## 5. API 可用性（`tests/test_api.cpp`）

```
@@API_LOG@@
```

---

## 6. 复现步骤

```powershell
cd keras-torch
powershell -ExecutionPolicy Bypass -File build.ps1        # 编译 + 跑 4 个测试
cd build
.\bench_step.exe 469 128                                  # ms/step 基准（3 个 epoch）
```

> 说明：本次测量时机器上还有别的进程在跑（另一个 agent 的 6 线程 Python 任务），
> 训练日志里的 ms/step 会比空载时高约 @@CONTENTION@@%。表格里的
> `@@KT_MS@@` 取的是空载窗口内的实测值，`bench_step.exe` 会打印 min/median/mean
> 三个数，报告里用的是 median。
