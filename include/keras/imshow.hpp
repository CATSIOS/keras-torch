// ============================================================================
//  keras-torch : imshow.hpp
//
//  Windows 零依赖实时图像预览窗口（基于 Win32 GDI StretchDIBits）：
//    * imshow(img, title)             : 显示单张图 (H,W) / (H,W,1) / (H,W,3)
//    * imshow_grid(batch, title)      : 把 (N,H,W,C) 拼成网格实时刷新显示
//    * imshow_wait()                  : 阻塞直到窗口关闭（训练结束看终图用）
//    * save_bmp_grid(path, batch)     : 保存网格为 .bmp，资源管理器双击即看
//
//  特点：
//    * 无需 OpenCV / SDL / Python，只依赖系统自带 user32.lib + gdi32.lib；
//    * 单窗口复用、非阻塞刷新，训练过程中实时观看生成图像演化；
//    * 自动适配 [0, 1]（sigmoid）与 [-1, 1]（tanh）像素范围。
// ============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include <keras/tensor.hpp>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  if defined(_MSC_VER)
#    pragma comment(lib, "user32.lib")
#    pragma comment(lib, "gdi32.lib")
#  endif
#endif

namespace keras {

namespace imshow_detail {

inline uint8_t to_u8(float v, bool neg_one_to_one) {
    if (neg_one_to_one) v = (v + 1.0f) * 0.5f;
    v = std::max(0.0f, std::min(1.0f, v));
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

// 把 (N, H, W, C) 或 (N, H, W) 拼成一张 top-down BGRA 网格图
inline void build_grid_bgra(const Tensor& t, int rows, int cols, int pad,
                            std::vector<uint8_t>& bgra, int& out_w, int& out_h) {
    if (t.rank() != 3 && t.rank() != 4)
        throw std::runtime_error("imshow_grid: expected 3D (N,H,W) or 4D (N,H,W,C) tensor");
    const int n = t.dim(0);
    const int h = t.dim(1);
    const int w = t.dim(2);
    const int c = (t.rank() == 4) ? t.dim(3) : 1;
    if (n <= 0 || h <= 0 || w <= 0) return;

    if (cols <= 0 && rows <= 0) {
        cols = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
        rows = (n + cols - 1) / cols;
    } else if (cols <= 0) {
        cols = (n + rows - 1) / rows;
    } else if (rows <= 0) {
        rows = (n + cols - 1) / cols;
    }

    // 检测像素范围：若存在 < -0.05 的值，则按 [-1, 1] 映射到 [0, 1]
    float min_v = 0.0f;
    for (float v : t.data)
        if (v < min_v) min_v = v;
    const bool neg_range = (min_v < -0.05f);

    out_w = cols * w + (cols + 1) * pad;
    out_h = rows * h + (rows + 1) * pad;
    bgra.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4, 32);  // 深灰边框

    const size_t img_stride = static_cast<size_t>(h) * static_cast<size_t>(w) * static_cast<size_t>(c);
    for (int idx = 0; idx < n && idx < rows * cols; ++idx) {
        const int r = idx / cols;
        const int col = idx % cols;
        const int y0 = pad + r * (h + pad);
        const int x0 = pad + col * (w + pad);
        const float* src = t.ptr() + static_cast<size_t>(idx) * img_stride;

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t si = (static_cast<size_t>(y) * w + x) * c;
                uint8_t R = 0, G = 0, B = 0;
                if (c == 1) {
                    const uint8_t g = to_u8(src[si], neg_range);
                    R = G = B = g;
                } else {
                    R = to_u8(src[si + 0], neg_range);
                    G = to_u8(src[si + (c > 1 ? 1 : 0)], neg_range);
                    B = to_u8(src[si + (c > 2 ? 2 : 0)], neg_range);
                }
                const size_t di = (static_cast<size_t>(y0 + y) * out_w + (x0 + x)) * 4;
                bgra[di + 0] = B;
                bgra[di + 1] = G;
                bgra[di + 2] = R;
                bgra[di + 3] = 255;
            }
        }
    }
}

#if defined(_WIN32)
class LiveWindow {
public:
    static LiveWindow& instance() {
        static LiveWindow win;
        return win;
    }

    void show(const std::vector<uint8_t>& bgra, int img_w, int img_h, const std::string& title,
              int scale = 0) {
        if (img_w <= 0 || img_h <= 0 || bgra.empty()) return;
        if (closed_by_user_) return;

        bgra_ = bgra;
        img_w_ = img_w;
        img_h_ = img_h;

        if (scale <= 0) {
            scale = std::max(1, 448 / std::max(img_w, img_h));
        }
        const int win_w = img_w * scale;
        const int win_h = img_h * scale;

        if (!hwnd_) {
            create_window(win_w, win_h, title);
        } else {
            SetWindowTextA(hwnd_, title.c_str());
        }

        if (hwnd_) {
            InvalidateRect(hwnd_, nullptr, FALSE);
            UpdateWindow(hwnd_);
            pump_messages();
        }
    }

    void wait_until_closed() {
        if (!hwnd_ || closed_by_user_) return;
        MSG msg;
        while (hwnd_ && !closed_by_user_ && GetMessageA(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }

private:
    LiveWindow() = default;

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        auto* self = reinterpret_cast<LiveWindow*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
        if (msg == WM_PAINT && self && !self->bgra_.empty()) {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc;
            GetClientRect(hwnd, &rc);
            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = self->img_w_;
            bmi.bmiHeader.biHeight = -self->img_h_;  // 负值表示 top-down（不上下颠倒）
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            SetStretchBltMode(hdc, COLORONCOLOR);
            StretchDIBits(hdc, 0, 0, rc.right - rc.left, rc.bottom - rc.top, 0, 0, self->img_w_,
                          self->img_h_, self->bgra_.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
            EndPaint(hwnd, &ps);
            return 0;
        }
        if (msg == WM_CLOSE && self) {
            self->closed_by_user_ = true;
            DestroyWindow(hwnd);
            self->hwnd_ = nullptr;
            return 0;
        }
        return DefWindowProcA(hwnd, msg, wp, lp);
    }

    void create_window(int client_w, int client_h, const std::string& title) {
        HINSTANCE hinst = GetModuleHandleA(nullptr);
        static bool registered = false;
        const char* cls_name = "KerasTorchLivePreviewWindow";
        if (!registered) {
            WNDCLASSA wc{};
            wc.lpfnWndProc = wnd_proc;
            wc.hInstance = hinst;
            wc.lpszClassName = cls_name;
            wc.hCursor = LoadCursorA(nullptr, MAKEINTRESOURCEA(32512));  // IDC_ARROW (兼容 UNICODE)
            wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
            RegisterClassA(&wc);
            registered = true;
        }
        RECT rc{0, 0, client_w, client_h};
        const DWORD style = WS_OVERLAPPEDWINDOW;
        AdjustWindowRect(&rc, style, FALSE);
        hwnd_ = CreateWindowExA(0, cls_name, title.c_str(), style, CW_USEDEFAULT, CW_USEDEFAULT,
                                rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, hinst,
                                nullptr);
        if (hwnd_) {
            SetWindowLongPtrA(hwnd_, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
            ShowWindow(hwnd_, SW_SHOW);
        }
    }

    void pump_messages() {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }

    HWND hwnd_ = nullptr;
    bool closed_by_user_ = false;
    std::vector<uint8_t> bgra_;
    int img_w_ = 0;
    int img_h_ = 0;
};
#endif

}  // namespace imshow_detail

// ---------------------------------------------------------------------------
// 公开接口
// ---------------------------------------------------------------------------

// 把一批图像 (N, H, W, C) 拼成网格并实时刷新到预览窗口（非阻塞）
inline void imshow_grid(const Tensor& batch_imgs, const std::string& title = "keras-torch preview",
                        int rows = 0, int cols = 0, int scale = 0, int pad = 2) {
#if defined(_WIN32)
    std::vector<uint8_t> bgra;
    int w = 0, h = 0;
    imshow_detail::build_grid_bgra(batch_imgs, rows, cols, pad, bgra, w, h);
    imshow_detail::LiveWindow::instance().show(bgra, w, h, title, scale);
#else
    (void)batch_imgs; (void)title; (void)rows; (void)cols; (void)scale; (void)pad;
#endif
}

// 显示单张图像 (H, W) / (H, W, 1) / (H, W, 3)
inline void imshow(const Tensor& img, const std::string& title = "keras-torch preview",
                   int scale = 0) {
    Tensor batch = img;
    if (img.rank() == 2) batch = img.reshaped({1, img.dim(0), img.dim(1), 1});
    else if (img.rank() == 3) batch = img.reshaped({1, img.dim(0), img.dim(1), img.dim(2)});
    imshow_grid(batch, title, 1, 1, scale, 0);
}

// 阻塞等待用户关闭预览窗口（可选：放在 main 末尾保留最后一帧）
inline void imshow_wait() {
#if defined(_WIN32)
    imshow_detail::LiveWindow::instance().wait_until_closed();
#endif
}

// 把一批图像拼成网格保存为标准 24-bit .bmp（Windows 直接双击查看）
inline void save_bmp_grid(const std::string& path, const Tensor& batch_imgs, int rows = 0,
                          int cols = 0, int pad = 2) {
    std::vector<uint8_t> bgra;
    int w = 0, h = 0;
    imshow_detail::build_grid_bgra(batch_imgs, rows, cols, pad, bgra, w, h);
    if (w <= 0 || h <= 0) return;

    const int row_bytes = (w * 3 + 3) & ~3;
    const uint32_t img_bytes = static_cast<uint32_t>(row_bytes * h);
    const uint32_t file_bytes = 54 + img_bytes;

    uint8_t hdr[54]{};
    hdr[0] = 'B';
    hdr[1] = 'M';
    std::memcpy(hdr + 2, &file_bytes, 4);
    const uint32_t off = 54;
    std::memcpy(hdr + 10, &off, 4);
    const uint32_t bih_size = 40;
    std::memcpy(hdr + 14, &bih_size, 4);
    const int32_t bw = w, bh = -h;  // top-down
    std::memcpy(hdr + 18, &bw, 4);
    std::memcpy(hdr + 22, &bh, 4);
    const uint16_t planes = 1, bpp = 24;
    std::memcpy(hdr + 26, &planes, 2);
    std::memcpy(hdr + 28, &bpp, 2);
    std::memcpy(hdr + 34, &img_bytes, 4);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("save_bmp_grid: cannot write " + path);
    ofs.write(reinterpret_cast<const char*>(hdr), 54);
    std::vector<uint8_t> row(static_cast<size_t>(row_bytes), 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t si = (static_cast<size_t>(y) * w + x) * 4;
            row[static_cast<size_t>(x) * 3 + 0] = bgra[si + 0];
            row[static_cast<size_t>(x) * 3 + 1] = bgra[si + 1];
            row[static_cast<size_t>(x) * 3 + 2] = bgra[si + 2];
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
    }
}

}  // namespace keras
