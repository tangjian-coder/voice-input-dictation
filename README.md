# Voice Input Dictation

Windows 上的按住说话听写工具：按住 **F4** 说话，松开后自动识别并把文字输入到当前光标位置。

支持两种识别后端：

- **本地 Qwen3-ASR-1.7B**：通过 WSL2 中的 vLLM 常驻服务识别，默认后端，速度快、无需联网。
- **云端 ASR**：OpenAI 兼容接口，作为可选后端或本地失败时的兜底。
- 浮窗右侧会显示当前实际使用的后端：`本地`、`云端` 或 `回退云端`。

> 已在 Windows 11 + WSL2 Ubuntu 24.04 + NVIDIA RTX 3090 环境下验证。

## 功能特性

- 按住 F4 录音，松开自动识别并上屏；使用 SendInput 直接输入 Unicode 文字。
- 本地与云端自动切换：本地服务不可用或请求失败时，按配置回退云端。
- 启动时自动拉起 WSL 中的 vLLM 服务，并在就绪后预热模型。
- 底部胶囊浮窗显示录音波形、识别状态、结果预览和后端标签。
- 崩溃/卡死保护：`Ctrl+Alt+R` 复位当前录音，`Ctrl+Alt+Q` 退出并带 3 秒看门狗。
- 录音结束后统一进行中文标点整理（句中 `。！？` 转逗号，保留句末标记）。
- 本地配置 `configs/config.json` 默认被 Git 忽略，不会误提交真实接口地址或密钥环境变量名。

## 整体架构

```mermaid
flowchart LR
    A[按住 F4] --> B[持久化麦克风流]
    B --> C[松开 F4 / 60 秒自动停止]
    C --> D[WAV 编码]
    D --> E{backend}
    E -->|local| F[WSL vLLM<br/>Qwen3-ASR-1.7B]
    E -->|cloud| G[云端 ASR 接口]
    F -->|失败且允许回退| G
    F --> K[可选本地标点恢复<br/>ct-punc CPU 模型]
    K --> H[normalize_punctuation]
    G --> H
    H --> I[SendInput 上屏]
    H --> J[浮窗预览 + 后端标签]
```

本地服务由 `scripts/local_asr.sh` 管理，vLLM 监听 `0.0.0.0:18000`，模型为 `Qwen3-ASR-1.7B`。Windows 程序通过 `127.0.0.1:18000` 访问 WSL 中的服务。

## 环境要求

- Windows 10/11
- Python 3.12（Windows 原生）
- WSL2 + Ubuntu 24.04（本地后端需要）
- NVIDIA GPU（本地后端需要；已验证 RTX 3090 24GB）
- 麦克风

## 安装

### 1. Windows 端

在仓库根目录执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e .
# 可选：本地听写结果外挂标点恢复模块（CPU 运行，依赖 sherpa-onnx）
.\.venv\Scripts\python.exe -m pip install -e ".[punctuation]"
# 可选：开发/测试工具
.\.venv\Scripts\python.exe -m pip install ruff mypy pytest
```

### 2. WSL 本地模型服务

以下命令在 WSL 的 Ubuntu 中执行。`scripts/local_asr.sh` 默认使用这些路径：

- 虚拟环境：`~/venvs/vllm`
- 模型目录：`~/models/Qwen3-ASR-1.7B`

```bash
# 确认 WSL 能看到 GPU
nvidia-smi

# 安装 vLLM 与音频依赖（验证版本：vLLM 0.35.0）
python3 -m venv ~/venvs/vllm
~/venvs/vllm/bin/python -m pip install -U pip
~/venvs/vllm/bin/python -m pip install -U "vllm[audio]"

# 下载模型
mkdir -p ~/models
~/venvs/vllm/bin/hf download Qwen/Qwen3-ASR-1.7B \
  --local-dir ~/models/Qwen3-ASR-1.7B
```

如果 Triton 编译时报 `Python.h: No such file or directory`，需要提供 Python 头文件。可以安装系统包：

```bash
sudo apt-get update && sudo apt-get install -y python3-dev
```

或像当前脚本默认配置一样放到本地目录（不需要 sudo）：

```bash
mkdir -p ~/pkgs ~/sysroot
cd ~/pkgs
apt-get download python3.12-dev libpython3.12-dev
dpkg-deb -x python3.12-dev_*.deb ~/sysroot
dpkg-deb -x libpython3.12-dev_*.deb ~/sysroot
```

`scripts/local_asr.sh` 会自动把 `~/sysroot/usr/include/python3.12` 和 `~/sysroot/usr/include` 加入 `CPATH`。

手动检查服务：

```bash
bash scripts/local_asr.sh status   # running / stopped
bash scripts/local_asr.sh start    # 前台运行 vLLM（通常由程序自动启动）
bash scripts/local_asr.sh stop     # 停止服务
```

脚本支持环境变量覆盖：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LOCAL_ASR_MODEL_DIR` | `~/models/Qwen3-ASR-1.7B` | 模型目录 |
| `LOCAL_ASR_MODEL_NAME` | `Qwen3-ASR-1.7B` | vLLM 服务名，需与配置 `local_model` 一致 |
| `LOCAL_ASR_PORT` | `18000` | 服务端口，需与配置 `local_endpoint` 端口一致 |
| `LOCAL_ASR_HOST` | `0.0.0.0` | vLLM 绑定地址；WSL2 NAT 下供 Windows `localhost` 转发访问 |
| `LOCAL_ASR_GPU_UTIL` | `0.35` | vLLM 显存占用比例 |

> 默认绑定 `0.0.0.0` 是为了让 Windows 通过 WSL2 的 localhost 转发访问服务。该服务没有认证，请勿把 18000 端口暴露到局域网或公网；如使用 WSL mirrored 网络且无需外部访问，可设置 `LOCAL_ASR_HOST=127.0.0.1`。Windows 的 8000 端口可能被 Hyper-V 动态保留端口段占用，因此默认使用 18000。

冷启动需要加载模型并编译/捕获 CUDA Graph，约 **90 秒**；就绪后单条识别通常为 0.1–0.3 秒。服务就绪前按 F4 会走云端回退（状态显示“回退云端”）。

### 3. 配置

```powershell
Copy-Item configs\config.example.json configs\config.json
```

`configs/config.json` 已被 `.gitignore` 忽略，可以安全填写本地真实配置。示例：

```json
{
  "backend": "local",
  "endpoint": "https://api.example.com/v1/chat/completions",
  "model": "your-cloud-asr-model",
  "api_key_env": "CLOUD_ASR_API_KEY",
  "local_endpoint": "http://127.0.0.1:18000/v1/audio/transcriptions",
  "local_model": "Qwen3-ASR-1.7B",
  "fallback_to_cloud": true,
  "local_autostart": true,
  "local_punctuation_restore": false,
  "local_punctuation_model": "",
  "local_wsl_distro": "Ubuntu-24.04",
  "hotkey": "f4",
  "quit_hotkey": "ctrl+alt+q",
  "language": "zh",
  "sample_rate": 16000,
  "max_seconds": 60,
  "device": null
}
```

配置项说明：

| 键 | 默认值 | 说明 |
|---|---|---|
| `backend` | `local` | `local` 或 `cloud` |
| `endpoint` | 占位值 | 云端 OpenAI 兼容 Chat Completions 地址 |
| `model` | 占位值 | 云端模型名 |
| `api_key_env` | `CLOUD_ASR_API_KEY` | 存放云端 API Key 的环境变量名 |
| `local_endpoint` | `http://127.0.0.1:18000/v1/audio/transcriptions` | 本地 OpenAI 兼容转录接口 |
| `local_model` | `Qwen3-ASR-1.7B` | 本地 vLLM 服务名 |
| `fallback_to_cloud` | `true` | 本地失败时是否自动回退云端 |
| `local_autostart` | `true` | 启动听写程序时是否自动拉起 WSL 本地服务（`local_asr.sh` 仅支持默认 Qwen3-ASR-1.7B；非默认 `local_model` 需外部启动服务，自检在 `false` 时只探测健康并预热，不拉起脚本） |
| `local_punctuation_restore` | `false` | 是否为本地识别结果调用外挂标点恢复（仅含中文文本启用，`language=en` 时跳过；补标点后再走 `normalize_punctuation` 规则） |
| `local_punctuation_model` | `""` | 可选标点模型的 `model.onnx` 本地路径（需使用 `ct-punc` / CT-Transformer ONNX 导出，如 `sherpa-onnx` 兼容格式，配套 `tokens.json` 放在同目录；开启恢复时必填，路径不存在/加载失败时记日志并 60 秒内冷却降级，返回原始本地文本而不触发云端回退） |
| `local_wsl_distro` | `Ubuntu-24.04` | WSL 发行版名称 |
| `hotkey` | `f4` | 按住说话热键 |
| `quit_hotkey` | `ctrl+alt+q` | 退出热键（固定支持） |
| `language` | `zh` | `zh`、`en` 或 `auto` |
| `sample_rate` | `16000` | 录音采样率 |
| `max_seconds` | `60` | 单次录音上限（秒） |
| `device` | `null` | 输入设备索引，`null` 使用系统默认设备 |

云端兜底需要设置对应环境变量，例如：

```powershell
$env:CLOUD_ASR_API_KEY = "your-key"
```

如果本地配置里把 `api_key_env` 改成了其他名字，请设置对应环境变量。

## 使用

```powershell
# 启动听写（程序会自行拉起 WSL 本地服务）
.\start-dictate.bat

# 或者前台运行
.\.venv\Scripts\python.exe .\src\dictate.py

# 自检：local_autostart=true 时会拉起并预热本地服务；local_autostart=false 时只探测健康并预热，不拉起脚本
.\.venv\Scripts\python.exe .\src\dictate.py --self-test

# 查看可用输入设备
.\.venv\Scripts\python.exe .\src\dictate.py --list-devices
```

热键：

| 热键 | 作用 |
|---|---|
| 按住 `F4` | 录音，松开后识别并输入文字 |
| `Ctrl+Alt+R` | 取消当前/排队录音并重置状态 |
| `Ctrl+Alt+Q` | 退出程序（带 3 秒看门狗） |

浮窗后端标签：

- **本地**（绿色）：实际使用本地 Qwen3-ASR-1.7B
- **云端**（蓝色）：`backend=cloud` 时使用云端
- **回退云端**（橙色）：本地请求失败，自动切到云端

## 开发与测试

```powershell
.\.venv\Scripts\ruff.exe format src tests
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe -q
```

当前测试覆盖配置校验、云端/本地转录、失败回退、取消、浮窗状态机、热键、音频流、单实例、退出生命周期、浮窗后端标签等。

## 已知限制

- 本地模型冷启动约 90 秒；就绪前会回退云端（如果开启并已配置）。
- 运行中本地 vLLM 崩溃后不会自动重启；本会话后续会走云端回退，重启听写程序可重新拉起本地服务。
- 本地服务依赖 WSL2、`~/venvs/vllm`、`~/models/Qwen3-ASR-1.7B` 和 Python 头文件，换机器/换用户需要调整脚本或环境。
- 本地请求只尝试一次，失败即回退云端；云端请求保留原有重试逻辑。
- 仅支持 Windows（SendInput、全局热键和分层浮窗均为 Win32 实现）。

## 隐私说明

- 本地模式音频只在本机：Windows 程序 → `127.0.0.1:18000` → WSL vLLM；WSL 内 vLLM 默认监听 `0.0.0.0` 以便 localhost 转发，请确保防火墙不将该端口暴露到局域网或公网。
- 启用云端回退时，音频会发送到 `configs/config.json` 中配置的 `endpoint`。
- 日志只记录耗时和字符数，不记录识别原文；错误片段会做脱敏并截断。
- 真实配置与密钥环境变量名不要提交到 Git；仓库只提供 `configs/config.example.json` 占位配置。

## License

[MIT](LICENSE)
