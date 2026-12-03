# LightBox

[![PyPI](https://img.shields.io/pypi/v/lightbox-cull?style=flat-square&logo=pypi&logoColor=white&color=18181b)](https://pypi.org/project/lightbox-cull/)
[![CI](https://img.shields.io/github/actions/workflow/status/olioDuan/LightBox/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/olioDuan/LightBox/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-18181b?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-52525b?style=flat-square)](LICENSE)

[English](README.md) | 简体中文

**LightBox** 是一款本地运行的摄影选片工具。默认完全离线，不需要上传原片，也不会直接删除任何文件；既可以作为独立的桌面/网页软件使用，也能通过 Skill 和 MCP 接入 Claude、Cursor、Codex，在对话里直接完成选片和整理。

## 为什么做 LightBox

拍完一场照片回来，往往要在几百上千张连拍里一张张筛掉拍糊、闭眼和重复帧；而市面上的 AI 选片工具大多需要上传云端或按月订阅。LightBox 希望把这件事留在本地，并守住三条底线：

- **默认完全离线**：合焦与清晰度评估、曝光异常、闭眼检测、连拍分组、语义搜图和人脸聚类全部在本地完成，不强制联网，也不需要配置 API Key。
- **绝不硬删除原片**：代码层面禁止对照片目录调用删除接口；所有清理操作都需要人工确认后，以同卷原子移动的方式放进 `Lightbox_Quarantine/` 隔离目录，随时可以整批或单张还原。
- **尊重创作意图**：浅景深虚化、追焦摇拍、慢门长曝、刻意剪影或高调雪景都有保护机制，不会轻易被误判成废片；拿不准的画面会单独放进存疑区，交给你自己决定。

## 主要功能

- **本地筛片与连拍分组**：自动挑出手抖、严重失焦、极端过曝/欠曝和闭眼废片；将连拍自动成组并推荐最锐的一张；RAW+JPEG 与 Live Photo 同组联动，不会只移走一半。
- **可逆隔离清理**：移动文件前先生成可审阅的执行计划并做安全校验，确认后再执行，支持一键回滚。
- **本地搜图、人物归档与拍摄复盘**：内置本地 SigLIP 2 自然语言搜图和以图搜相似、人脸聚类命名及按人物导出，并提供单次拍摄的废片构成统计。
- **可选 AI 复核（`Cmd+K` / `Ctrl+K`）**：需要帮着复核存疑片或用自然语言选片时，可以在内置助手里接入 OpenAI、Anthropic、Gemini、任意 OpenAI 兼容接口或本地 Ollama。

## 快速开始

需要 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/)。

### 方式一：独立桌面 / 网页软件

免克隆仓库，直接在浏览器启动：

```bash
uvx --from lightbox-cull lightbox ui
```

或以原生桌面窗口运行：

```bash
uvx --from 'lightbox-cull[desktop]' lightbox app
```

如果需要长期使用并创建系统双击图标（macOS `~/Applications/LightBox.app`、Windows `.lnk`、Linux `.desktop`）：

```bash
uv tool install 'lightbox-cull[desktop]'
lightbox install-app
```

想先体验界面、不扫描自己的照片库，可以直接生成演示样例：

```bash
uvx --from lightbox-cull lightbox demo
```

> **可选扩展**：需要处理 HEIC 格式时可附加 `heic`（例如 `lightbox-cull[desktop,heic]`）。Linux 下使用桌面窗口模式需要系统安装 GTK 绑定（`python3-gi gir1.2-webkit2-4.1`）或 `PySide6`。

### 方式二：接入 Claude / Cursor / Codex

支持两种使用方式，按场景自动配合：

1. **聊天直接传图选片（零安装）** — 在 Claude Code、Cursor 或 Codex 中加载 `skills/lightbox-cull/SKILL.md`，把几张照片直接拖进对话框即可让模型挑糊片、比连拍或选最佳张，不需要在本地安装 LightBox。
2. **本地整夹扫描与整理（MCP）** — 配置 LightBox MCP Server 后，可直接扫描整个拍摄目录、联动处理 RAW/HEIC/Live Photo、本地搜图，并在你确认后安全隔离废片。

**Claude Desktop / Cursor**（也可以在软件内 **设置 → 在 Claude / Cursor 中使用** 一键复制对应客户端的配置）：

```json
{
  "mcpServers": {
    "lightbox": {
      "command": "uvx",
      "args": ["--from", "lightbox-cull", "lightbox", "mcp"]
    }
  }
}
```

**Claude Code**：

```bash
claude mcp add lightbox -- uvx --from lightbox-cull lightbox mcp
```

**Codex**（`~/.codex/config.toml`）：

```toml
[mcp_servers.lightbox]
command = "uvx"
args = ["--from", "lightbox-cull", "lightbox", "mcp", "--transport", "stdio"]
```

如果 macOS / Windows 的桌面客户端找不到 `uvx`，把配置里的 `"uvx"` 换成终端执行 `which uvx` 得到的完整路径即可。

## 目录结构

```text
LightBox/
├── src/lightbox/          # 核心筛片引擎、SafeFS 安全隔离、SQLite 存储、API、CLI 与 MCP 服务
├── web/                   # React + TypeScript 前端源码（构建产物输出到 src/lightbox/web_dist/）
├── skills/lightbox-cull/  # 面向 Claude / Cursor / Codex 的双模式选片 Skill
├── benchmarks/            # 合成测试数据集生成与检出准确率基准脚本
├── scripts/               # 静态防删除检查与场景词表构建脚本
└── tests/                 # 离线单元测试、API、CLI 与 MCP 契约测试
```

## 常见问题

**我的照片会被上传到云端吗？**
不会。基础筛片、清晰度与曝光检测、连拍分组、本地搜图和人脸聚类全部在本机运行。只有在你主动下载可选本地模型（SigLIP 2 / InsightFace），或自己在设置里配置外部 AI 接口并手动发起复核时，才会产生网络请求。

**会误删我的原片吗？**
不会。整个代码库通过 `ruff`（`TID251`）和 `scripts/check_no_delete.py` 在 CI 层强制禁止直接删除文件。整理废片始终采用「先草拟计划 → 人工确认 → 同卷移入隔离目录」的流程，且保留完整还原记录。

**支持哪些照片格式？**
常见 JPEG / PNG / WebP、LibRaw (`rawpy`) 支持的各品牌相机 RAW（自动与同名 JPEG 成组）、Live Photo，以及通过 `lightbox-cull[heic]` 可选启用的 HEIC。

## 本地开发与验证

```bash
git clone https://github.com/olioDuan/LightBox.git
cd LightBox
uv sync

# 代码规范、防删除检查、架构边界校验、类型检查与离线测试
uv run ruff check .
uv run python scripts/check_no_delete.py
uv run lint-imports
uv run mypy src
uv run pytest
```

修改 `web/` 下的前端代码后，重新构建静态产物：

```bash
cd web
npm install
npm run build
```

## 许可协议

Apache-2.0。第三方依赖与按需下载模型的许可说明见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
