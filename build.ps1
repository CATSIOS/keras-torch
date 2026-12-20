# ============================================================================
#  keras-torch : build.ps1  ——  一键构建 + 跑测试（Windows + MSVC + LibTorch CPU）
#
#  用法：
#      powershell -ExecutionPolicy Bypass -File build.ps1              # 全量：编译 + 跑测试
#      powershell -ExecutionPolicy Bypass -File build.ps1 -SkipRun     # 只编译
#      powershell -ExecutionPolicy Bypass -File build.ps1 -SkipUser    # 跳过 3 轮 MNIST 验收（省时间）
#      powershell -ExecutionPolicy Bypass -File build.ps1 -Bench       # 额外跑 ms/step 基准
#
#  依赖：
#      * Visual Studio 2022/2026（MSVC，C++20）
#      * LibTorch 2.x CPU 版（默认 C:\libtorch，可用 -LibTorch 指到别处）
#      * keras-cpp 的 include（默认 ..\keras-cpp\include，可用 -KerasCpp 指定）
#
#  产物全在 build\ 下。
# ============================================================================
param(
    [string]$LibTorch = "C:\libtorch",
    [string]$KerasCpp = "",
    [switch]$SkipRun,
    [switch]$SkipUser,
    [switch]$Bench,
    [string]$Threads = ""     # 例如 -Threads 4；不传就用库的默认值
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repo

if (-not $KerasCpp) { $KerasCpp = Join-Path (Split-Path -Parent $repo) "keras-cpp\include" }
if (-not (Test-Path (Join-Path $KerasCpp "keras\tensor.hpp"))) {
    throw "找不到 keras-cpp 的头文件：$KerasCpp（用 -KerasCpp 指到 keras-cpp\include）"
}
if (-not (Test-Path (Join-Path $LibTorch "include\torch\csrc\api\include\torch\torch.h"))) {
    throw "找不到 LibTorch：$LibTorch（用 -LibTorch 指到 libtorch 根目录）"
}

# ---- 找 vcvars64.bat ----
function Find-VcVars {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $candidates = @()
    if (Test-Path $vswhere) {
        foreach ($p in (& $vswhere -all -products * -property installationPath 2>$null)) {
            $candidates += (Join-Path $p "VC\Auxiliary\Build\vcvars64.bat")
        }
    }
    $candidates += Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    $candidates += Get-ChildItem "C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    return $null
}
$vcvars = Find-VcVars
if (-not $vcvars) { throw "没找到 vcvars64.bat：需要装 Visual Studio 的「使用 C++ 的桌面开发」" }
Write-Host "工具链: $vcvars"
Write-Host "LibTorch: $LibTorch"
Write-Host "keras-cpp include: $KerasCpp"

New-Item -ItemType Directory -Force -Path (Join-Path $repo "build") | Out-Null

# torch 2.x 的头文件用了 C++20（/std:c++17 会直接报 C7555）
$cxxFlags = "/nologo /EHsc /std:c++20 /O2 /MD /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /bigobj"
$incTorch = "/I `"$LibTorch\include`" /I `"$LibTorch\include\torch\csrc\api\include`""
$incKt    = "/I `"$repo\include`" /I `"$KerasCpp`""
$libs     = "/link /LIBPATH:`"$LibTorch\lib`" torch.lib torch_cpu.lib c10.lib"

function Build-Target([string]$src, [string]$exe, [switch]$Torch) {
    # 注意 include 顺序：keras-torch/include 必须在 keras-cpp/include 之前，
    # 否则 <keras/keras.hpp> 会命中 keras-cpp 的那份（两者的 Layer 完全不同）。
    $link = ""
    if ($Torch) {
        $flags = $cxxFlags + " /I `"$repo\include`" /I `"$repo\tests`" /I `"$KerasCpp`" $incTorch"
        $link = $libs
    } else {
        $flags = $cxxFlags + " /I `"$repo\tests`" /I `"$KerasCpp`""
    }
    $line = 'call "' + $vcvars + '" >nul 2>&1 && cd /d "' + $repo + '" && cl ' + $flags +
            ' "' + $src + '" /Fe:"' + $exe + '" /Fo:build\ ' + $link
    Write-Host "编译 $src -> $exe"
    $out = cmd /c $line 2>&1
    if ($LASTEXITCODE -ne 0) {
        $out | Where-Object { $_ -match "error" } | Select-Object -First 20 | ForEach-Object { Write-Host $_ -ForegroundColor Red }
        throw "编译失败：$src"
    }
    ($out | Where-Object { $_ -match "warning C" } | Select-Object -First 3) | ForEach-Object { Write-Host $_ -ForegroundColor DarkYellow }
}

# ---- 1) 对拍参考数据（只用 keras-cpp，不链接 torch）----
Build-Target "tests\gen_ref.cpp" "build\gen_ref.exe"

# ---- 2) 需要 LibTorch 的四个程序 ----
Build-Target "tests\test_parity.cpp" "build\test_parity.exe" -Torch
Build-Target "tests\test_api.cpp"    "build\test_api.exe"    -Torch
Build-Target "tests\bench_step.cpp"  "build\bench_step.exe"  -Torch
if (-not $SkipUser) { Build-Target "tests\test_user.cpp" "build\test_user.exe" -Torch }

Write-Host ""
Write-Host "编译完成。运行测试..." -ForegroundColor Green
if ($SkipRun) { return }

$env:PATH = "$LibTorch\lib;$env:PATH"
if ($Threads) { $env:KERAS_TORCH_THREADS = $Threads }
Set-Location (Join-Path $repo "build")

# ---- 3) 层级对拍 ----
Write-Host "`n=== [1/4] gen_ref（keras-cpp 侧生成参考数据） ===" -ForegroundColor Cyan
& .\gen_ref.exe
if ($LASTEXITCODE -ne 0) { throw "gen_ref 失败" }

Write-Host "`n=== [2/4] test_parity（keras-torch 侧逐层对拍） ===" -ForegroundColor Cyan
& .\test_parity.exe
$parityCode = $LASTEXITCODE

Write-Host "`n=== [3/4] test_api（imp / save-load / BestModel / History） ===" -ForegroundColor Cyan
& .\test_api.exe
$apiCode = $LASTEXITCODE

if (-not $SkipUser) {
    Write-Host "`n=== [4/4] test_user（原样用户代码，3 轮 MNIST） ===" -ForegroundColor Cyan
    $t0 = Get-Date
    & .\test_user.exe
    $userCode = $LASTEXITCODE
    Write-Host ("耗时 " + ((Get-Date) - $t0).TotalSeconds + " s，退出码 $userCode")
}

if ($Bench) {
    Write-Host "`n=== 附加：bench_step（ms/step） ===" -ForegroundColor Cyan
    & .\bench_step.exe 469 128
}

Write-Host ""
if ($parityCode -ne 0 -or $apiCode -ne 0) { Write-Host "有测试失败" -ForegroundColor Red; exit 1 }
Write-Host "全部通过" -ForegroundColor Green
