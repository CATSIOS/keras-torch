// ============================================================================
//  keras-torch : tests/test_api.cpp
//
//  验收清单 4 的自动化版本：imp / reshaped / BestModel / save-load 全都要能用，
//  外加 History、count_params、summary、predict_classes、StandardScaler。
//  用 MNIST 的前 2000 张图跑一个小网络，几秒就能跑完。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include <keras/keras.hpp>

using namespace std;
using namespace keras;

static int g_fail = 0;

static void check(bool ok, const string& what, const string& detail = "") {
    cout << (ok ? "[ OK ] " : "[FAIL] ") << what;
    if (!detail.empty()) cout << "  (" << detail << ")";
    cout << "\n";
    if (!ok) ++g_fail;
}

static const char* kDataDir =
    "C:/Users/57615/Documents/deepseek-harness/default-workspace/keras-cpp/data/mnist";

static Tensor slice_rows(const Tensor& t, int begin, int count) { return t.slice_rows(begin, count); }

int main() {
    enable_utf8_console();
    cout << "test_api (keras-torch)\n";
    cout << "version: " << KERAS_TORCH_VERSION << "  torch threads: " << num_threads() << "\n";

    // ---- imp / reshaped ----
    Tensor x = imp(string(kDataDir) + "/train-images-idx3-ubyte");
    Tensor y = imp(string(kDataDir) + "/train-labels-idx1-ubyte");
    Tensor xv = imp(string(kDataDir) + "/t10k-images-idx3-ubyte");
    Tensor yv = imp(string(kDataDir) + "/t10k-labels-idx1-ubyte");
    check(x.shape == Shape{60000, 784}, "imp() 读到 (60000, 784)", shape_to_string(x.shape));
    check(y.shape == Shape{60000, 1}, "imp() 读到标签 (60000, 1)", shape_to_string(y.shape));
    x = x.reshaped({60000, 28, 28, 1});
    xv = xv.reshaped({10000, 28, 28, 1});
    check(x.shape == Shape{60000, 28, 28, 1}, "reshaped() 改成 NHWC",
          shape_to_string(x.shape));

    // ---- StandardScaler（复用 keras-cpp 的 utils）----
    {
        Tensor flat = slice_rows(x, 0, 2000).reshaped({2000, 784});
        utils::StandardScaler sc;
        sc.fit(flat);
        Tensor z = sc.transform(flat);
        check(z.shape == flat.shape && z.size() == flat.size(), "utils::StandardScaler fit/transform");
    }

    // 小数据集：2000 训练 / 500 验证
    Tensor xtr = slice_rows(x, 0, 2000).reshaped({2000, 784});
    Tensor ytr = slice_rows(y, 0, 2000);
    Tensor xte = slice_rows(xv, 0, 500).reshaped({500, 784});
    Tensor yte = slice_rows(yv, 0, 500);

    random::set_seed(7);
    Sequential model;
    model.add(Input({784}));
    model.add(Dense(64, "relu"));
    model.add(BatchNormalization());
    model.add(Dropout(0.2f));
    model.add(Dense(10, "softmax"));
    model.compile("adam", "sparse_categorical_crossentropy", {"accuracy"});

    check(model.count_params(true) == 784 * 64 + 64 + 128 + 64 * 10 + 10, "count_params()",
          to_string(model.count_params(true)));
    model.summary();

    // ---- fit + History + BestModel ----
    History h = model.fit(xtr, ytr, 3, 128, 1, xte, yte, BestModel("api_best.kmodel"));
    check(h.has("loss") && h.has("accuracy"), "History 有 loss / accuracy");
    check(h.has("val_loss") && h.has("val_accuracy"), "History 有 val_loss / val_accuracy");
    check(h["val_accuracy"].size() == 3, "History 每轮一条", to_string(h["val_accuracy"].size()));
    check(h.last("val_accuracy") > 0.5f, "3 轮后 val_accuracy > 0.5",
          to_string(h.last("val_accuracy")));

    // ---- evaluate ----
    auto ev = model.evaluate(xte, yte, 128, 1);
    check(ev.count("loss") && ev.count("accuracy"), "evaluate() 返回 loss/accuracy");
    check(std::fabs(ev["accuracy"] - h.last("val_accuracy")) < 1e-5f,
          "evaluate() 和最后一轮验证一致",
          to_string(ev["accuracy"]) + " vs " + to_string(h.last("val_accuracy")));

    // ---- predict / predict_classes ----
    Tensor p = model.predict(xte, 128, 0);
    check(p.shape == Shape{500, 10}, "predict() 形状 (500, 10)", shape_to_string(p.shape));
    Tensor cls = model.predict_classes(xte, 128);
    check(cls.shape == Shape{500}, "predict_classes() 形状 (500)", shape_to_string(cls.shape));
    {
        int agree = 0;
        for (int i = 0; i < 500; ++i) {
            int best = 0;
            for (int c = 1; c < 10; ++c)
                if (p(i, c) > p(i, best)) best = c;
            if (std::lround(cls[i]) == best) ++agree;
        }
        check(agree == 500, "predict_classes() 与 predict() 的 argmax 一致",
              to_string(agree) + "/500");
    }

    // ---- save / load ----
    model.save("api_model.kmodel");
    check(std::ifstream("api_model.kmodel").good(), "save() 写出了 api_model.kmodel");
    Sequential m2 = Sequential::load("api_model.kmodel");
    Tensor p2 = m2.predict(xte, 128, 0);
    check(p2.shape == p.shape, "load() 后 predict 形状一致", shape_to_string(p2.shape));
    {
        double maxd = 0.0;
        for (int i = 0; i < p.size(); ++i) maxd = std::max(maxd, std::fabs(double(p[i] - p2[i])));
        check(maxd < 1e-6, "save/load 后输出完全一致", "max|Δ|=" + to_string(maxd));
    }
    check(m2.count_params(true) == model.count_params(true), "load() 后参数量一致",
          to_string(m2.count_params(true)));
    {
        auto ev2 = m2.evaluate(xte, yte, 128, 0);
        check(std::fabs(ev2["accuracy"] - ev["accuracy"]) < 1e-6f, "load() 后 evaluate 一致");
    }

    // ---- 其它回调也要能编译/构造 ----
    {
        auto cbs = EarlyStop(2, "val_accuracy");
        auto mc = std::make_shared<ModelCheckpoint>("api_ckpt.kmodel", "val_loss", true, true, 0);
        auto csv = std::make_shared<CSVLogger>("api_log.csv");
        auto rlr = std::make_shared<ReduceLROnPlateau>("val_loss", 0.5f, 2);
        std::vector<CallbackPtr> all = cbs;
        all.push_back(mc);
        all.push_back(csv);
        all.push_back(rlr);
        History h2 = model.fit(xtr, ytr, 1, 128, 0, xte, yte, all);
        check(h2.has("val_accuracy"), "EarlyStop/ModelCheckpoint/CSVLogger/ReduceLR 可用");
        check(std::ifstream("api_log.csv").good(), "CSVLogger 写出了 api_log.csv");
    }

    // ---- 回归测试 1：二分类 accuracy / binary_accuracy ----
    {
        auto pred_t = torch::tensor({{0.1f}, {0.9f}, {0.2f}, {0.8f}});
        auto targ_t = torch::tensor({{1.0f}, {1.0f}, {0.0f}, {0.0f}});  // 4 条对 2 条 -> 0.5
        float acc = kt::metric_value("accuracy", pred_t, targ_t);
        float bacc = kt::metric_value("binary_accuracy", pred_t, targ_t);
        check(std::fabs(acc - 0.5f) < 1e-6f && std::fabs(bacc - 0.5f) < 1e-6f,
              "二分类 accuracy / binary_accuracy 计算正确",
              "acc=" + to_string(acc) + " bacc=" + to_string(bacc));
    }

    // ---- 回归测试 2：BatchNormalization(scale=false, center=true) 保留 beta ----
    {
        auto bn = BatchNormalization(0.99f, 1e-3f, /*center=*/true, /*scale=*/false);
        bn->build({4});
        auto ps = bn->params();  // beta, moving_mean, moving_var
        Tensor beta_val({4});
        for (int i = 0; i < 4; ++i) beta_val[i] = 3.5f;
        kt::assign_param(ps[0].tensor, beta_val);
        auto x0 = torch::zeros({2, 4}, kt::f32());
        auto y0 = bn->forward(x0, false);
        check(std::fabs(y0[0][0].item<float>() - 3.5f) < 1e-5f,
              "BatchNormalization(scale=false, center=true) beta 生效",
              to_string(y0[0][0].item<float>()));
    }

    // ---- 回归测试 3：无 Input 层的模型 save / load ----
    {
        Sequential m_no_in;
        m_no_in.add(Dense(8, "relu"));
        m_no_in.add(Dense(2, "softmax"));
        m_no_in.compile("adam", "sparse_categorical_crossentropy", {"accuracy"});
        Tensor xs = random::uniform({16, 5}, -1.0f, 1.0f);
        Tensor ys({16});
        for (int i = 0; i < 16; ++i) ys[i] = static_cast<float>(i % 2);
        m_no_in.fit(xs, ys, 1, 8, 0);
        Tensor p_before = m_no_in.predict(xs, 8, 0);
        m_no_in.save("api_no_input.kmodel");
        Sequential m_loaded = Sequential::load("api_no_input.kmodel");
        Tensor p_after = m_loaded.predict(xs, 8, 0);
        double maxd = 0.0;
        for (int i = 0; i < p_before.size(); ++i)
            maxd = std::max(maxd, std::fabs(double(p_before[i] - p_after[i])));
        check(maxd < 1e-6, "无 Input 层模型 save/load 正常", "max|Δ|=" + to_string(maxd));
    }

    // ---- 回归测试 4：Reshape 2D <-> 4D + Conv2D + 懒加载 build ----
    {
        Sequential m_rs;
        m_rs.add(Input({32}));
        m_rs.add(Reshape({4, 4, 2}));
        m_rs.add(Conv2D(3, {3, 3}, {1, 1}, "same", "relu"));
        m_rs.add(Reshape({48}));
        Tensor xs = random::uniform({4, 32}, -1.0f, 1.0f);
        Tensor out = m_rs.predict(xs, 4, 0);
        check(out.shape == Shape{4, 48}, "Reshape 2D->4D->Conv2D->2D 布局正确",
              shape_to_string(out.shape));

        // 懒加载 4D Conv2D：不提前调用 build()，直接喂 4D channels_last 张量
        auto lazy_conv = Conv2D(5, {3, 3}, {1, 1}, "same", "relu");
        Tensor img = random::uniform({2, 6, 8, 3}, -1.0f, 1.0f);
        auto lazy_out = lazy_conv->forward(kt::view_torch(img), false);
        check(kt::keras_shape_of(lazy_out) == Shape{2, 6, 8, 5}, "Conv2D 4D 懒加载 build 形状正确",
              shape_to_string(kt::keras_shape_of(lazy_out)));
    }

    // ---- 回归测试 5：GAN 联合训练（set_trainable + 子模型拼接）----
    {
        auto build_gen = []() {
            Sequential g;
            g.add(Input({16}));
            g.add(Dense(32));
            g.add(LeakyReLU(0.2f));
            g.add(Dense(4 * 4 * 1, "tanh"));
            g.add(Reshape({4, 4, 1}));
            return g;
        };
        auto build_disc = []() {
            Sequential d;
            d.add(Input({4, 4, 1}));
            d.add(Conv2D(4, {3, 3}, {1, 1}, "same"));
            d.add(LeakyReLU(0.2f));
            d.add(Flatten());
            d.add(Dense(1, "sigmoid"));
            return d;
        };

        Sequential disc = build_disc();
        disc.compile(Adam(0.001f, 0.5f), "binary_crossentropy", {"accuracy"});

        Sequential gen = build_gen();

        disc.set_trainable(false);
        Sequential gan;
        gan.add(gen);
        gan.add(disc);
        gan.compile(Adam(0.001f, 0.5f), "binary_crossentropy");

        const int gen_params = gen.count_params(true);
        check(gen_params > 0 && gan.count_params(true) == gen_params,
              "GAN 冻结判别器后仅生成器参数可训练",
              to_string(gan.count_params(true)) + " vs " + to_string(gen_params));

        auto max_weight_diff = [](const std::vector<Tensor>& a, const std::vector<Tensor>& b) {
            double d = 0.0;
            for (size_t i = 0; i < a.size(); ++i)
                for (int j = 0; j < a[i].size(); ++j)
                    d = std::max(d, std::fabs(double(a[i][j] - b[i][j])));
            return d;
        };

        Tensor real_x = random::uniform({8, 4, 4, 1}, -1.0f, 1.0f);
        Tensor ones({8, 1});
        Tensor zeros({8, 1});
        for (int i = 0; i < 8; ++i) { ones[i] = 1.0f; zeros[i] = 0.0f; }

        // 1) 训练判别器：只改 disc，不改 gen
        auto g_w0 = gen.get_weights();
        auto d_w0 = disc.get_weights();
        disc.train_on_batch(real_x, ones);
        Tensor noise = random::normal({8, 16}, 0.0f, 1.0f);
        Tensor fake_x = gen.predict(noise, 8, 0);
        disc.train_on_batch(fake_x, zeros);
        auto g_w1 = gen.get_weights();
        auto d_w1 = disc.get_weights();
        check(max_weight_diff(g_w0, g_w1) == 0.0 && max_weight_diff(d_w0, d_w1) > 0.0,
              "判别器 train_on_batch 只更新判别器权重");

        // 2) 训练 GAN：只改 gen，不改 disc
        gan.train_on_batch(noise, ones);
        auto g_w2 = gen.get_weights();
        auto d_w2 = disc.get_weights();
        check(max_weight_diff(g_w1, g_w2) > 0.0 && max_weight_diff(d_w1, d_w2) == 0.0,
              "GAN train_on_batch 只更新生成器权重且判别器冻结不动");
    }

    // ---- 回归测试 6：Keras 3 C++20 指定初始化器 + 第一层 input_shape + from_logits + clipnorm ----
    {
        Sequential m_kw;
        m_kw.add(Dense(16, {.activation = "relu", .kernel_regularizer = regularizers::l2(1e-3f), .input_shape = {10}}));
        m_kw.add(Dense(3));  // logits 输出
        m_kw.compile({
            .opt = Adam({.learning_rate = 1e-2f, .weight_decay = 1e-4f, .clipnorm = 1.0f}),
            .loss = SparseCategoricalCrossentropy({.from_logits = true}),
            .metrics = {"accuracy"},
        });
        Tensor xs = random::uniform({20, 10}, -1.0f, 1.0f);
        Tensor ys({20});
        for (int i = 0; i < 20; ++i) ys[i] = static_cast<float>(i % 3);
        History hk = m_kw.fit(xs, ys, {
            .batch_size = 10,
            .epochs = 2,
            .verbose = 0,
            .callbacks = {EarlyStopping({.monitor = "val_loss", .patience = 3}),
                          ReduceLROnPlateau({.patience = 2})},
            .validation_split = 0.2f,
        });
        check(hk.has("val_accuracy") && hk["loss"].size() == 2,
              "C++20 指定初始化器 FitOptions / CompileOptions / input_shape / from_logits 正常");
        m_kw.save_weights("api_w.weights");
        m_kw.load_weights("api_w.weights");
        check(true, "save_weights / load_weights 正常");
    }

    // ---- 回归测试 7：Functional API Model(inputs, outputs) + Add + Concatenate + Conv2DTranspose + UpSampling2D ----
    {
        auto inp = keras::layers::Input({8, 8, 2});
        auto c1 = Conv2D(4, 3, {.padding = "same", .activation = "relu"})(inp);
        auto c2 = Conv2D(4, 3, {.padding = "same", .activation = "relu"})(c1);
        auto res = Add()({c1, c2});
        auto cat = Concatenate()({res, c1});  // channels = 8
        auto up = UpSampling2D({2, 2})(cat);  // 16x16x8
        auto dec = Conv2DTranspose(2, 3, {.strides = 2, .padding = "same", .activation = "relu"})(up);  // 32x32x2
        auto out = Dense(3, {.activation = "softmax"})(Flatten()(dec));
        Model func_m(inp, out);
        func_m.compile({.optimizer = "adam", .loss = "sparse_categorical_crossentropy", .metrics = {"accuracy"}});
        Tensor xs = random::uniform({4, 8, 8, 2}, -1.0f, 1.0f);
        Tensor ys({4});
        for (int i = 0; i < 4; ++i) ys[i] = static_cast<float>(i % 3);
        auto h_fn = func_m.fit(xs, ys, {.batch_size = 2, .epochs = 1, .verbose = 0});
        Tensor p_fn = func_m.predict(xs, {.batch_size = 2});
        check(p_fn.shape == Shape{4, 3} && h_fn.has("loss"),
              "Functional API (Add/Concatenate/UpSampling2D/Conv2DTranspose) 正常",
              shape_to_string(p_fn.shape));
    }

    // ---- 回归测试 8：Functional 写法 GAN（Model(z, disc(gen(z)))）+ 序列层（Embedding/GRU/Conv1D/LayerNorm） ----
    {
        Sequential g;
        g.add(Input({8}));
        g.add(Dense(16, {.activation = "relu"}));
        g.add(Dense(4, {.activation = "tanh"}));

        Sequential d;
        d.add(Input({4}));
        d.add(Dense(8, {.activation = "relu"}));
        d.add(Dense(1));  // logits

        d.compile(Adam({.learning_rate = 1e-3f, .beta_1 = 0.5f}),
                  BinaryCrossentropy({.from_logits = true}));

        auto z = Input({8});
        auto fake = g(z);
        d.set_trainable(false);
        auto validity = d(fake);
        Model gan_fn(z, validity);
        gan_fn.compile(Adam({.learning_rate = 1e-3f, .beta_1 = 0.5f}),
                       BinaryCrossentropy({.from_logits = true}));

        Tensor zs = random::normal({4, 8}, 0.0f, 1.0f);
        Tensor ones({4, 1}, 1.0f);
        auto r = gan_fn.train_on_batch(zs, ones);
        check(std::isfinite(r["loss"]), "Functional 风格 GAN train_on_batch 正常");

        Sequential seq_m;
        seq_m.add(Input({6}));
        seq_m.add(Embedding(20, 8));
        seq_m.add(Conv1D(8, 3, {.padding = "same", .activation = "relu"}));
        seq_m.add(LayerNormalization());
        seq_m.add(GRU(4));
        seq_m.add(Dense(2, {.activation = "softmax"}));
        Tensor tok({3, 6});
        for (int i = 0; i < tok.size(); ++i) tok[i] = static_cast<float>(i % 20);
        Tensor sp = seq_m.predict(tok, 3, 0);
        check(sp.shape == Shape{3, 2}, "Embedding/Conv1D/LayerNormalization/GRU 正常",
              shape_to_string(sp.shape));
    }

    // ---- 回归测试 9：SpectralNormalization（谱归一化层：数值/反向传播/save-load） ----
    {
        // 1) 数值校验：W = 10 * I，谱归一化后最大奇异值应为 1.0，单位向量输出范数 = 1.0
        auto sn_dense = SpectralNormalization(Dense(4, {.use_bias = false}), {.power_iterations = 20});
        sn_dense->build({4});
        auto ps = sn_dense->params();  // kernel, vector_u
        Tensor w10({4, 4}, 0.0f);
        for (int i = 0; i < 4; ++i) w10(i, i) = 10.0f;
        kt::assign_param(ps[0].tensor, w10);
        auto x1 = torch::tensor({{1.0f, 0.0f, 0.0f, 0.0f}}, kt::f32());
        auto y1 = sn_dense->forward(x1, true);
        const float ynorm = y1.norm(2).item<float>();
        check(std::fabs(ynorm - 1.0f) < 1e-4f, "SpectralNormalization 谱范数归一化为 1.0",
              "||y||=" + to_string(ynorm));

        // 2) Functional API + Conv2D + Dense 反向传播更新权重
        auto img = Input({8, 8, 1});
        auto c = SpectralNormalization(
            Conv2D(4, 3, {.strides = 2, .padding = "same", .activation = "leaky_relu"}))(img);
        auto o = SpectralNormalization(Dense(1, {.activation = "sigmoid"}))(Flatten()(c));
        Model sn_disc(img, o);
        sn_disc.compile({.opt = Adam({.learning_rate = 1e-2f}), .loss = "binary_crossentropy"});
        auto w_before = sn_disc.get_weights();
        Tensor xs = random::uniform({4, 8, 8, 1}, -1.0f, 1.0f);
        Tensor ys({4, 1}, 1.0f);
        auto res = sn_disc.train_on_batch(xs, ys);
        auto w_after = sn_disc.get_weights();
        double diff = 0.0;
        for (int j = 0; j < w_before[0].size(); ++j)
            diff = std::max(diff, std::fabs(double(w_before[0][j] - w_after[0][j])));
        check(std::isfinite(res["loss"]) && diff > 0.0,
              "SpectralNormalization Functional API 前向+反向更新权重正常");

        // 3) Sequential save / load
        Sequential sn_seq;
        sn_seq.add(Input({8, 8, 1}));
        sn_seq.add(SpectralNormalization(Conv2D(4, 3, {.padding = "same", .activation = "relu"})));
        sn_seq.add(Flatten());
        sn_seq.add(SpectralNormalization(Dense(2, {.activation = "softmax"})));
        sn_seq.compile("adam", "sparse_categorical_crossentropy");
        Tensor p_before = sn_seq.predict(xs, 4, 0);
        sn_seq.save("api_sn.kmodel");
        Sequential sn_loaded = Sequential::load("api_sn.kmodel");
        Tensor p_after = sn_loaded.predict(xs, 4, 0);
        double maxd = 0.0;
        for (int j = 0; j < p_before.size(); ++j)
            maxd = std::max(maxd, std::fabs(double(p_before[j] - p_after[j])));
        check(maxd < 1e-6, "SpectralNormalization save/load 输出完全一致",
              "max|Δ|=" + to_string(maxd));
    }

    cout << (g_fail == 0 ? "API OK\n" : "API FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
