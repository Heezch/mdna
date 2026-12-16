# MDNA 开发交接｜Gemini

你接手的是一个 Python 核酸结构建模项目。近期要回答的研究问题是：在给定双链 DNA 的三维中心线与端点约束下，能否在初始放置阶段同时降低严重骨架断距与跨帧碱基碰撞，并保留可复核的碱基配对和局部构象。已有代码可生成和诊断候选。最新相位试验给出了计数下降但严重碰撞加深的反例。

## 恢复工作环境

| 情况 | 起点 | 需要核对 |
|---|---|---|
| 同一台电脑 | 使用保存这份文档的 MDNA 工作区。 | 从仓库根目录检查 `git status --short --branch` 和 `git rev-parse HEAD`。先读当前 `AGENTS.md`，保留未跟踪工件。 |
| 换机器，优先恢复实验 | 解包 `mdna-0.2.0.dev1-source.zip` 到新目录。该包基于 `fdff8ca` 并包含后续实验文件，可用现有项目依赖运行。 | 核对归档 SHA-256。解包目录是源码快照，Git 历史需单独从 fork 恢复。工作区规则以新宿主与用户当次授权为准。 |
| 换机器，保留 Git 历史 | 从 fork 取得 `codex/mdna-structure-modeling`，核对 `98555ef00972edc9dc4ead9452781495a1d300f5`。 | 在单独目录解开归档，逐项比对后补齐未跟踪的 JSON 与所需说明。归档声明版本 `0.2.0.dev1`，分支代码声明 `0.2.0`。整包覆盖会混合版本与协作记录。 |

归档的 SHA-256 为 `81024d0999ff99d69f67833e71c711e8b0690a851e347c04143e692c6554e3f2`。归档内的源码和近期急弯报告已抽查，当前交接三份文档需单独随行。校验值也可通过 PowerShell 的 `Get-FileHash <归档路径> -Algorithm SHA256` 或 Linux 的 `sha256sum -c SHA256SUMS` 复核。[本地归档](../../dist/mdna-0.2.0.dev1/mdna-0.2.0.dev1-source.zip) · [项目 fork](https://github.com/Milucoloryn/mdna/tree/codex/mdna-structure-modeling)

项目要求 Python ≥3.10，依赖以 `pyproject.toml` 为准。历史验证环境为 WSL Ubuntu 22.04 的已有 Conda 环境。OpenMM CPU 松弛历史使用 `dip2`，Python 3.10.18。Gemmi 用于独立 mmCIF 回读。Windows 默认 Python 3.13 在交接环境中缺 pytest。先检验当前解释器、导入和权限，再记录依赖缺口。工作区历史授权限于本机已安装环境和项目内开发。接手时重新确认权限，安装依赖、远端计算、提交、推送、删除和外发按用户当次授权执行。

## 首轮复算

进入仓库根目录或解包后的源码根目录。先读 `docs/guide/release-evidence.md` 与 `docs/guide/open-path-bend-qc.md` 的末尾，再用可用的项目解释器运行以下命令。PowerShell 与 Bash 均可直接执行代码块中的单行命令。探针输出写入新文件，方便与冻结报告比较。

```text
python -B -m pytest -q -p no:cacheprovider
python -B scripts/gap_benchmarks/probe_resampled_initial_placement.py --source artifacts/gap_benchmarks/open_path_resampling_torsion_caps_20261127.json artifacts/gap_benchmarks/open_path_resampling_torsion_caps_20261128.json --joint-phase --output artifacts/gap_benchmarks/gemini_joint_phase_replay.json
```

全量 197 项通过是归档记录。重新运行时应登记实际数量、环境和警告。对复算 JSON 按 seed 核对输入哈希、固定帧中心、轮次、终止状态、最短固定原子距离、最长 O3′–P、严重阈值计数、三类连接角和综合状态。预期能重现两例综合失败及最近固定原子距离恶化的方向。跨环境数值精度差异需记录。复算脚本引用一串上游布帧与旋转报告，使用完整源码归档可以保留这条依赖链。详细指标见 [工作总结](WORK_SUMMARY.md)。

首轮实验只改基准探针。冻结两例 60° 输入、序列、帧中心和原筛查阈值，复查现有候选接受规则为何容许最短距离恶化。对照记录严重接触深度与计数、最长断距与严重断距计数、两链连接角、周期扭转及筛查失败项。先对当前相位候选复评分，确认反例如何被拒绝。若没有候选同时达标，保留无可行候选的结果，再把局部方向自由度列为单独假设。找到候选后再用冻结规则评估一条未参与调参的曲线和一个直线对照。以 [PRD 的 P0 验收](PRD.md#p0-开放路径-dna-初始放置)记录结果。

## 源码与证据入口

| 要查的内容 | 先打开 |
|---|---|
| DNA 公开构建入口、帧和模板坐标 | `mdna/nucleic.py` → `mdna/path_geometry.py`、`mdna/spline.py` → `mdna/generators.py` |
| 联系路径指标与原子质量 | `mdna/structure_qc.py`、`scripts/gap_benchmarks/evaluate_open_path_bends.py`、`probe_open_path_resampling.py`、`probe_resampled_orientation.py`、`probe_resampled_initial_placement.py`（脚本后缀路径同在 `scripts/gap_benchmarks/`） |
| 显式化学、组装、补缺和导出 | `mdna/chemistry.py`、`mdna/geometry.py`、`mdna/rna_fragments.py`、`mdna/dna_fragments.py`、`mdna/structure_export.py` |
| 报告与来源 | `artifacts/gap_benchmarks/`、`artifacts/rna_pilot/`、`docs/guide/` |
| 设计、已定路线和逐轮记录 | `DESIGN.md`、`PLAN.md`、`PROGRESS.md`。根目录的 `PROJECT_ENTRY.md` 和 `HANDOFF.md` 含历史状态，以具体 SHA 和对应工件判断新旧。 |

路径坐标通常以 nm 表示，原子诊断通常用 Å。显式碱基帧接口要求调用方说明单位，帧为原点及右手正交三轴。补链涉及反向链索引。先核对帧序号、残基号和原子索引的映射，再据原子碰撞做局部搜索。锚定补缺的真值应在搜索后读取，尽量留出独立结构家族。

## 可直接粘贴给 Gemini 的启动指令

> 接手 MDNA 核酸结构建模项目。用中文记录。先读当前工作区的 AGENTS.md、本交接文档、WORK_SUMMARY.md 和 PRD.md。核对当前 Git SHA 或归档哈希、测试环境和未跟踪工件。保留已有工作。第一项按 PRD P0 复放两条 48 bp 急弯曲线，定位相位搜索让近接触计数下降却让最严重碰撞恶化的接受条件。用冻结输入做一个独立对照，输出每种几何指标、原子或连接标识、候选拒绝原因和终止状态。先在基准脚本里验证，再判断是否适合进入公开 API。若复算失败，给出准确的命令、环境和缺失项，并继续可独立核查的工作。把软件验证、局部几何、整链质量和科学验收分别记录。沿用现有 PLAN.md 和 PROGRESS.md 记录后续实施。
