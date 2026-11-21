# Build and run the HLS kernel + testbench as a normal program, without Vitis.
# This is a fast functional check (equivalent to Vitis C simulation while data_t is float).
#
#   powershell -File hls/scripts/build_native.ps1                         # per-layer check, 10 golden images
#   powershell -File hls/scripts/build_native.ps1 --n-acc 10000           # + full CIFAR-10 accuracy
#
# Compiler: clang from the 'ziglang' pip package in .venv (pip install -r requirements.txt).
# Same compiler for everyone, no Visual Studio / Windows SDK needed. Extra args go to the testbench.
$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$out = Join-Path $repo "hls\build\native"
New-Item -ItemType Directory -Force $out | Out-Null

$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$exe = Join-Path $out "tb_resnet8.exe"

& $py -m ziglang c++ -O2 -std=c++17 -Wno-unknown-pragmas -target x86_64-windows-gnu `
    "$repo\hls\src\resnet8.cpp" "$repo\hls\tb\tb_resnet8.cpp" -o $exe
if ($LASTEXITCODE -ne 0) { throw "compile failed" }

& $exe (Join-Path $repo "data") @args
exit $LASTEXITCODE
