param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  Live2D Float - B站虚拟主播实时抠图桌宠一键启动" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host ""

# 1. 查找内置便携 uv.exe 或系统 PATH 中的 uv
$UvBin = $null
$BundledUv = Join-Path $Root "tools\uv.exe"
if (Test-Path $BundledUv) {
    $UvBin = $BundledUv
} else {
    $Cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($Cmd) {
        $UvBin = $Cmd.Source
    }
}

if (-not $UvBin) {
    Write-Host "[提示] 未检测到 uv，正在自动安装环境管理器 uv..." -ForegroundColor Yellow
    if ($DryRun) {
        Write-Host "[DryRun] 将执行官方 uv 安装脚本"
        exit 0
    }
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $FallbackUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $FallbackUv) {
        $UvBin = $FallbackUv
    } else {
        Write-Host "[错误] uv 安装失败，请检查网络连接后重试。" -ForegroundColor Red
        Read-Host "按回车键退出"
        exit 1
    }
}

Write-Host "[环境] 使用 uv: $UvBin"

# 2. 默认配置国内 HuggingFace 镜像（如需官方源可提前设置 HF_ENDPOINT=https://huggingface.co）
if ([string]::IsNullOrWhiteSpace($env:HF_ENDPOINT)) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
}
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# 3. 首次启动自动识别本机显卡并初始化独立 .venv
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "[1/2] 首次启动，正在自动检测本机显卡并配置运行环境..." -ForegroundColor Yellow
    $Backend = "openvino"

    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($NvidiaSmi) {
        & $NvidiaSmi.Source *> $null
        if ($LASTEXITCODE -eq 0) {
            $Backend = "cuda"
        }
    }

    if ($Backend -eq "openvino") {
        try {
            $Gpus = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ";"
            if ($Gpus -match "AMD|Radeon") {
                $Backend = "directml"
            }
        } catch {
            # 忽略 WMI 查询异常，回退默认 openvino
        }
    }

    if ($Backend -eq "cuda") {
        Write-Host "[检测结果] NVIDIA 独显 -> 安装 CUDA 满血版环境（首次需下载 PyTorch CUDA，请稍候）..." -ForegroundColor Green
        $SyncArgs = @("sync", "--extra", "cuda")
    } elseif ($Backend -eq "directml") {
        Write-Host "[检测结果] AMD 显卡 -> 安装 DirectML 通用硬件加速环境..." -ForegroundColor Green
        $SyncArgs = @("sync", "--extra", "directml")
    } else {
        Write-Host "[检测结果] Intel 核显 / NPU / 通用环境 -> 安装 OpenVINO 轻量环境..." -ForegroundColor Green
        $SyncArgs = @("sync")
    }

    if ($DryRun) {
        Write-Host "[DryRun] 将执行: `"$UvBin`" $($SyncArgs -join ' ')"
        exit 0
    }

    & $UvBin @SyncArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[错误] 环境初始化失败，请检查网络或代理设置后重试。" -ForegroundColor Red
        Read-Host "按回车键退出"
        exit 1
    }
}

# 4. 启动应用
Write-Host "[启动] 正在打开 Live2D Float..." -ForegroundColor Green
if ($DryRun) {
    Write-Host "[DryRun] 将执行: `"$UvBin`" run --no-sync live2d-float"
    exit 0
}

& $UvBin run --no-sync live2d-float
if ($LASTEXITCODE -ne 0) {
    Write-Host "[异常] 程序退出，错误码: $LASTEXITCODE" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit $LASTEXITCODE
}
