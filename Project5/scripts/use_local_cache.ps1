# 在当前 PowerShell 会话内使用项目盘。不会改动系统配置或复制登录凭据。
$ProjectCache = Join-Path (Split-Path -Parent $PSScriptRoot) '.cache'
$env:TEMP = $env:TMP = $env:TMPDIR = Join-Path $ProjectCache 'tmp'
$env:UV_CACHE_DIR = Join-Path $ProjectCache 'uv'
$env:PIP_CACHE_DIR = Join-Path $ProjectCache 'pip'
$env:HF_HUB_CACHE = Join-Path $ProjectCache 'hub'
$env:HF_XET_CACHE = Join-Path $ProjectCache 'xet'
$env:HF_ASSETS_CACHE = Join-Path $ProjectCache 'assets'
$env:HF_MODULES_CACHE = Join-Path $ProjectCache 'modules'
$env:TORCH_HOME = Join-Path $ProjectCache 'torch'
$env:CUDA_CACHE_PATH = Join-Path $ProjectCache 'cuda'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $ProjectCache 'inductor'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
