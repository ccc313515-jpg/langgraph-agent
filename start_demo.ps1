# start_demo.ps1 — 一键把本项目变成公网可访问的在线演示
# 用法：双击 start_demo.bat，或在项目根目录执行：
#   powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
#
# 做的事情：
#   1) 后台启动 Streamlit（127.0.0.1:8501），已在运行则直接复用
#   2) 用 serveo.net 的 SSH 隧道把本地 8501 映射成一个 https 公网链接
# 保持这个窗口开着 = 在线；按 Ctrl+C 或关闭窗口 = 下线。
# 注意：免费隧道每次启动链接都会变，重启后把新链接发出去即可。

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$notes = Join-Path $root "notes"
if (-not (Test-Path $notes)) { New-Item -ItemType Directory -Path $notes | Out-Null }

$py = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "找不到 venv\Scripts\python.exe，请先按 README 第四节准备环境。"
    exit 1
}

$streamlitProc = $null
$sshProc = $null
$port = 8501

function Test-Streamlit {
    try {
        $r = Invoke-WebRequest -Uri ("http://127.0.0.1:" + $port + "/_stcore/health") -TimeoutSec 3 -UseBasicParsing
        return $r.StatusCode -eq 200
    } catch {
        return $false
    }
}

try {
    # ---------- 1. Streamlit ----------
    if (-not (Test-Streamlit)) {
        Write-Host "[1/2] 启动 Streamlit（后台，约 5~15 秒）..."
        $outLog = Join-Path $notes "_streamlit_out.log"
        $errLog = Join-Path $notes "_streamlit_err.log"
        $slArgs = @("-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "$port", "--browser.gatherUsageStats", "false")
        $streamlitProc = Start-Process -FilePath $py -ArgumentList $slArgs -WorkingDirectory $root -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
        $ok = $false
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 2
            if (Test-Streamlit) { $ok = $true; break }
        }
        if (-not $ok) {
            Write-Host "Streamlit 启动失败，请看 notes\_streamlit_err.log"
            exit 1
        }
    } else {
        Write-Host "[1/2] 检测到 Streamlit 已在运行，直接复用"
    }
    Write-Host ("      本机地址 http://127.0.0.1:" + $port + " 已就绪")

    # ---------- 2. 公网隧道 ----------
    Write-Host "[2/2] 建立公网隧道（serveo.net）..."
    $ssh = Join-Path $env:WINDIR "System32\OpenSSH\ssh.exe"
    if (-not (Test-Path $ssh)) { $ssh = "ssh" }
    $sshOut = Join-Path $notes "_ssh_out.log"
    $sshErr = Join-Path $notes "_ssh_err.log"
    Remove-Item $sshOut, $sshErr -ErrorAction SilentlyContinue
    $sshArgs = @("-tt", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "ServerAliveInterval=30", "-o", "ExitOnForwardFailure=yes", "-R", ("80:127.0.0.1:" + $port), "serveo.net")
    $sshProc = Start-Process -FilePath $ssh -ArgumentList $sshArgs -RedirectStandardOutput $sshOut -RedirectStandardError $sshErr -WindowStyle Hidden -PassThru

    $url = $null
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 2
        if (Test-Path $sshOut) {
            $m = Select-String -Path $sshOut -Pattern "https://[A-Za-z0-9.-]+\.serveousercontent\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { $url = $m.Matches[0].Value; break }
        }
    }
    if (-not $url) {
        Write-Host "没拿到公网地址，请看 notes\_ssh_out.log"
        exit 1
    }

    Set-Content -Path (Join-Path $notes "public_url.txt") -Value $url -Encoding ascii
    try { Set-Clipboard -Value $url } catch {}

    Write-Host ""
    Write-Host "=============================================================="
    Write-Host " 公网链接（已复制到剪贴板，直接粘贴发给对方即可）："
    Write-Host (" " + $url)
    Write-Host "=============================================================="
    Write-Host " 第一次打开会出现 Serveo 的安全提示页，点 Continue to Site 即可进入。"
    Write-Host " 演示期间保持本窗口开着、电脑不要睡眠；按 Ctrl+C 或关闭窗口即停止。"
    Write-Host ""

    while ($true) { Start-Sleep -Seconds 30 }
} finally {
    if ($sshProc -and -not $sshProc.HasExited) { Stop-Process -Id $sshProc.Id -Force -ErrorAction SilentlyContinue }
    if ($streamlitProc -and -not $streamlitProc.HasExited) { Stop-Process -Id $streamlitProc.Id -Force -ErrorAction SilentlyContinue }
}