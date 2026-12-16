# MDNA 项目学术交接

**面向读者：** 熟悉核酸结构、结构生物学或分子模拟的研究者。  
**核查日期：** 2026-11-19（Asia/Shanghai）  
**项目目录：** `E:\workspaces\mdna`  
**上游代码基线：** `8fa36bfd9876c23ac76372b2a5b3a7900cc40579`（`main`）；当前工作树有未提交变更，详见 `git status --short --branch`。

## 2026-11-20 开放路径阶段增量

当前工作树以 fork 开发快照 `fdff8ca` 为提交基点。此后的固定曲线布帧、原子近接触筛查和局部朝向搜索保留在本地工作树。可从 [DNA 急弯诊断](docs/guide/open-path-bend-qc.md) 的固定端点章节复算。脚本支持逐步检查帧中心、位移、步距、O3′–P 连接和近接触，结果保存在 `artifacts/gap_benchmarks/`。

两条 48 bp 合成曲线经多连接局部朝向调整后，5 个目标距离回到筛查窗口，整链的连接角越界计数均未增加。两个双链模型仍各有超过 30 条过长连接，最大周期扭转变化超过 110°，整链综合原子筛查均失败。该路径流程仍用于产生和诊断初始坐标。实验结构与 RNA 路径及补缺的现行边界见 [发布证据](docs/guide/release-evidence.md)。

扭转敏感性对照表明，60° 变化上限保留全部 5 个局部目标的修复，把两例的最大周期改变量降至 36.58° 和 47.63°。30° 上限在一条曲线上保留 3 个目标，在另一条曲线上没有候选通过。各组仍需整链验证。复算参数、初始报告和完整候选计数见 [扭转敏感性比较](docs/guide/open-path-bend-qc.md#限制骨架扭转变化的敏感性比较)。

按同向二核苷酸与实验坐标比较，60° 档相对 119D 的受影响连接配对距离变化中位数分别为 −0.48° 和 +0.91°。1WQY 只覆盖其中一条曲线的 4 个受影响连接，没有观察到距离更近的连接。后续接手时，模型的连接距离、角度和扭转应分别复核。复算见 [实验 DNA 扭转对照](docs/guide/open-path-bend-qc.md#用实验-dna-对照复核扭转)。

固定碱基条件下的 Amber14/GBn2 最小化显著减少了过长连接，但两例仍有 129 和 116 对固定原子近接触，最近约 0.5 Å，移动原子最大偏移 4.47–10.37 Å。后续应先降低初始碱基碰撞，再比较骨架松弛。在 `dip2` 可复算，未运行分子动力学轨迹。详见 [骨架最小化](docs/guide/open-path-bend-qc.md#固定碱基的骨架最小化)。

## 2026-11-19 阶段入口

[发布证据与使用边界](docs/guide/release-evidence.md) 汇总可复现结果。438D 的一个固定锚点单残基补缺窗口有跨条目候选。RNA 显式帧装配已有三、四残基候选通过原结构不对称单元检查；已完成的五、六残基对照仍无通过结果。

固定种子 3D 曲线的 DNA 原子对照中，平滑后近接触从 183 降至 23，仍有 67/94 条 O3′–P 距离未通过宽松筛查。后续试验固定路径帧中心，只调整朝向，相对同一套有界骨架修复基线，几何上不可达的连接由 7 降至 5，近接触由 11 降至 7。全部试验候选仍需通过键长、键角和近接触的联合检查。复算入口见 [急弯诊断](docs/guide/open-path-bend-qc.md)，执行顺序见 [当前计划](docs/superpowers/plans/2026-11-19-open-path-qc.md)，最新运行见 [进度](PROGRESS.md)。

## 交接要点

**本轮新增结果：** 已实现标准 DNA 单残基双锚闭合原型并完成 1BNA 条目留出复跑，但默认阈值下四个双链缺口窗口的 A/B 单链都没有可行候选，双链候选数为 0。它目前只证明搜索和失败诊断可运行，不能证明 DNA 缺口能够可靠闭合。完整拒绝计数和阈值见 `artifacts/gap_benchmarks/1bna_dna_gap_loo.json`；复算入口为 `scripts/gap_benchmarks/evaluate_1bna_dna_gap_loo.py`，接口边界见 `docs/guide/dna-gap-closure.md`。

新增来源内迁移诊断：对 1KX5 chain I 的 `TCA` 三残基窗口遮蔽中间残基，并从库中排除形成该缺口的两条精确 suite。搜索只使用真实上游/下游锚点帧和注册重原子；真值坐标在搜索后才读取。严格默认限值下无候选；探索性放宽共享原子最大位移至 2.0 Å、来源键长偏差至 0.30 Å 后有 2 个候选，最佳缺失残基 19 个重原子的 RMSD 为 0.371 Å（碱基 8 原子 0.274 Å；糖/磷酸 11 原子 0.428 Å；最大单原子偏差 0.604 Å）。这些是真值解封后的分析指标，未参与搜索或排序。该对照仍来自同一 1KX5 结构和核小体家族，且探索阈值超过正式限值，只是协议/接口诊断，不构成科学成功或独立泛化证据。复算入口与结果分别为 `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer.py` 和 `artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer.json`。

随后固定间隔面板覆盖 9 个 1KX5 chain I 三核苷酸窗口。只排除目标两条 suite 时，严格默认阈值 1/9 窗口有闭合（`GAA`，缺失位点 RMSD 0.158 Å），放宽阈值后 2/9 有候选。该 `GAA` 候选实际使用 chain J 上相同残基编号的两条 suite；成对排除这两条同索引跨链模板后，`GAA` 的严格和放宽搜索都变为 0 解。`TCA` 的两个放宽候选仍在，但同样只是同一 PDB/核小体家族内迁移。此面板揭示同条目另一链会造成强模板泄漏；不能将单窗口低 RMSD 或同源链留出称作独立正例。面板复算入口与工件为 `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer_panel.py` 和 `artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer_panel.json`。

跨条目复算进一步使用 1BNA 的 18 条 DNA suite 作为唯一模板，审计 1KX5 的完整 9 窗口面板。其中 7 个窗口因库内缺少所需二核苷酸上下文而明确标记 `unsupported_template_context`；只有 `GAT` 与 `GAA` 进入几何搜索。严格阈值、仅放宽共享界面/键长限值、以及放宽早期旋转/锚位移限值三组搜索均无候选。该报告区分了“模板覆盖不足”和“几何无解”；但仍只有一个模板条目和一个目标条目，不能作为软件普遍能力或独立家族验收。见 `scripts/gap_benchmarks/evaluate_1bna_to_1kx5_dna_gap_panel.py` 与 `artifacts/gap_benchmarks/1bna_to_1kx5_dna_gap_panel.json`。

为缓解覆盖不足，另从仓库已有的 3SV3 Taq DNA polymerase 复合物提取 17 个通过标准 A/C/G/T 原子与键合同的内部 suite，来自链 B/C 标准残基片段，覆盖 8 种上下文。该实验环境含聚合酶结合和人工碱基对背景；4C8M 是相近聚合酶体系，不把这两个条目计为两个独立家族。本轮 1BNA+3SV3 合并库共 35 个 suite、覆盖 13/16 种二核苷酸上下文；在相同 1KX5 九窗口面板中，6 个窗口进入求解、3 个因上下文缺失被明确拒绝，六个已搜索窗口的严格和探索运行都无候选。新覆盖没有转化为跨条目几何成功。提取物与比较工件见 `artifacts/gap_benchmarks/3sv3_dna_suites.json` 和 `artifacts/gap_benchmarks/1bna_3sv3_to_1kx5_dna_gap_panel.json`。

本轮继续从 RCSB PDB 引入 1WQY：标准合成 B-DNA 十聚体，2.00 Å X-ray 坐标，结晶条件为 D2O；关联论文还报告中子衍射水网络。只将标准连续 DA/DC/DG/DT 内部相邻对纳入，得到 14 条 suite、6 种上下文。与 1BNA+3SV3 合并后为 49 条 suite、14/16 种上下文。1KX5 九窗口中七个进入搜索，CAG 因缺少 AG、CTG 因缺少 CT 而拒绝；严格、装配限值探索及早期门限敏感性均无候选。此来源提升了覆盖但没有提升当前闭合成功率；一条 PDB 与两条链不等于独立结构家族验证。来源、SHA-256、复算命令和使用政策链接见 `artifacts/gap_benchmarks/README.md`；工件为 `1wqy_source.pdb`、`1wqy_dna_suites.json`、`1bna_3sv3_1wqy_to_1kx5_dna_gap_panel.json`。

为补足 `AG`/`CT` 上下文，新增 RCSB 119D 标准合成 B-DNA 十二聚体（`CGTAGATCTACG`，2.25 Å X-ray，结构中另有半占有 Mg²⁺，无蛋白复合物）。提取 18 个内部 suite 后，1BNA+3SV3+1WQY+119D 合计 67 个 suite、覆盖全部 16 种有向上下文。1KX5 九个窗口现在全部进入搜索，但严格、装配限值探索及早期门限敏感性仍均为零候选；因此上下文缺失已不再是此固定面板的唯一瓶颈。严格诊断显示多数组合仍在起始锚全重原子偏差处被拒，少数在端点帧处被拒。此数据仍只有 4 个来源条目，其中 3SV3 是聚合酶结合体系；不构成结构家族盲测或结构准确性验收。来源资料和哈希见 `artifacts/gap_benchmarks/README.md`。

四源报告的严格阶段计数表明：九个目标窗全部至少有起始锚偏差拒绝；CAG 的 6 个组合中 4 个先在起始锚门限、2 个在端点帧门限被拒，GAA 的 16 个组合中分别为 12 和 4。其余窗口的组合均在起始锚门限淘汰。当前需要改进的是锚约束下的构象放置/可变形度，而不是再单纯扩充序列上下文。WSL `md-env` 的 OpenMM 8.3.1 能加载 Amber14 蛋白/核酸、水参数文件，注册 DA/DC/DG/DT 模板且列出 Reference/CPU/CUDA；尚未建立体系或运行 MD。全套 WSL 回归为 157 passed、2 条 PyLk 回退警告，详见 `PROGRESS.md`。

随后将模板两端分别对齐到完整锚重原子，比较全锚 Kabsch 刚体拟合和基帧放置。在 164 对候选中，Kabsch 每个窗口都降低了锚残差中位数，但 0 对通过现有几何硬门槛；163 对首先未通过两种放置对缺失残基中间帧的一致性，另 1 对首先未通过共享残基几何。所有 164 对都未通过至少一项共享残基几何门槛。该结果不支持仅替换基帧对齐；下一步需要在保持锚原子精确固定的前提下改变缺失区构象。可复算报告见 `scripts/gap_benchmarks/diagnose_dna_anchor_fit_modes.py` 和 `artifacts/gap_benchmarks/dna_anchor_fit_comparison.json`。专项测试 2 passed；完整 WSL 回归 159 passed、2 条 PyLk 回退警告。WSL `md-env` 已用 119D 坐标加氢并成功创建 Amber14 DNA System（24 residues/760 particles），`amber14-all.xml` 与 `implicit/gbn2.xml` 可加载，但没有运行最小化或 MD。

诊断工件现记录各门限阶段的最小残差和实际到达该阶段的组合数；分项最小值不保证来自同一个候选。A 链窗口 4 和 B 链窗口 6 的全部起始锚拟合均超出 0.8 Å 限值。A 链窗口 6 的连接限值近失为 0.282 Å；只将该限值探索性放宽至 0.30 Å 后，候选仍因共享残基最大位移 1.242 Å 超过 0.8 Å 被淘汰。下一步应在锚点固定条件下检验内部构象/联合双链搜索，而不是据此放宽正式阈值。

MDNA 是 Python 工具包，当前围绕双链 DNA 的原子结构构建、修改、几何分析和 Monte Carlo 松弛组织。项目目标现已扩展为：对有明确化学定义和适用构象数据的核酸，沿三维路径构建原子模型，或在两个锚定片段间闭合缺口，并逐步扩展分析能力。架构设计和适用边界见 [`DESIGN.md`](DESIGN.md)。

第一步仍从标准 dsRNA 做功能原型，但这只是验证化学注册、路径放置和独立几何检查的切入点。Coot 已生成理想 A-form dsRNA；随后将 RCSB 同序列离子条件参考扩展为 4U3L、4U3O、4U3P、4U3R、4U47、4U78 六条目，并保存坐标、wwPDB 验证报告和两类 map coefficients。Coot 链 A 与 4U3R 实验链 A 的 167 个共同重原子叠合 RMSD 为 1.688 Å；这仅描述坐标差异，不是能量、密度拟合或一般 RNA 质量评估。HDF5 模板审计显示随包 U 缺少核糖 `O2'`。Hachimoji 映射已在 WSL 中通过构建和 B:S 突变的身份、键图核对；这些检查不能替代实验结构验证。

实验参考不是单个条目：六个 8-mer `UCGUACGA` 同序列结构覆盖 Ca(II)、Mn(II)、Sr(II)、Co(II)、Tb(III) 和 Cu(II) 条件。其坐标、报告、密度系数、SHA-256 和审计结果位于 `artifacts/rna_pilot/reference/ion_series/`；执行 `scripts/rna_pilot/audit_ion_series.py` 可复算哈希、链序列、RNA 验证项及系数到网格的转换。六个报告中，4U3L 和 4U3P 各有一个 B 链 G7 backbone outlier；其余条目无 RNA backbone outlier。所有报告均无 pucker outlier、链断裂或 RSRZ outlier。系数已成功转换为密度网格，但尚未对 MDNA 输出做 density fit。

该研究用 X3DNA 报告六个实验模型局部 helical rise 为 2.40–2.59 Å、twist 为 35.0–36.0°（均含标准差），是该序列/晶体条件下的基准，不是普适参数。4U3O、4U78、4U47 由 Ca(II) 条件晶体再浸泡其他离子；解释离子效应时要考虑这一结晶谱系。对应原始表格值见 `artifacts/rna_pilot/reference/ion_series/x3dna_published_parameters.json`。

## 项目信息在哪里

以下路径相对于 `E:\workspaces\mdna`：

| 内容 | 位置 | 用途 |
|---|---|---|
| 本交接文档 | `HANDOFF.md` | 学术交接、当前证据、问题边界和下一步 |
| 目标架构 | `DESIGN.md` | 任意已定义核酸化学的路径构建、缺口闭合、求解/验证分层 |
| 机器协作约定 | `AGENTS.md` | 本项目协作范围和证据记录规则 |
| 项目入口 | `PROJECT_ENTRY.md` | 目标、代码路径、化学支持盘点 |
| 阶段计划 | `PLAN.md` | 各阶段目标和可观察验收 |
| 进度与已核查证据 | `PROGRESS.md` | 截至日期的工作树、检查结果和未完成项 |
| 项目论文与安装入口 | `README.md`、`pyproject.toml`、`CHANGELOG.md` | 论文引用、依赖和版本变更线索 |
| 核心实现 | `mdna/` | 生成、几何、分析、修改及模拟代码 |
| 原子模板 | `mdna/atomic/bases/` | `BDNA_*.pdb` 与 `BDNA_*.h5` 模板；其他目录含特定非典型碱基结构 |
| Coot RNA 构建原型 | `scripts/rna_pilot/`、`artifacts/rna_pilot/` | 可复现命令、PDB、参数清单和当前限制 |
| 核酸路径/缺口闭合实施规格 | `docs/superpowers/specs/2026-10-27-nucleic-acid-path-and-gap-closure.md` | 跨阶段架构、化学输入合同、阶段验收及科学边界 |
| 当前执行计划 | `docs/superpowers/plans/2026-10-27-mdna-chemistry-contract.md` | 第一项子任务的文件范围、接口与验收步骤 |
| 标准 RNA 组件来源与审计 | `artifacts/rna_pilot/reference/ccd/`、`scripts/rna_pilot/audit_ccd_components.py` | RCSB CCD A/C/G/U 原始记录、SHA-256 清单和可复算字段审计；仅作化学定义输入 |
| CCD 单体到聚合物拟合审计 | `scripts/rna_pilot/evaluate_ccd_to_polymer_fit.py`、`artifacts/rna_pilot/reference/ccd_to_polymer_fit.json` | 六个 RNA 参考共 96 个单体、84 个相邻连接；量化 CCD 单体独立刚体放置造成的骨架和连接偏差 |
| 内部 RNA suite 实验片段库 | `scripts/rna_pilot/extract_rna_suite_library.py`、`artifacts/rna_pilot/reference/rna_suite_library.json` | 60 个内部 suite，覆盖 AC/CG/GU/UA；含观察坐标、CCD 内部态键图、`O3'–P` 边及来源哈希。其余 12 种二核苷酸未被该 8-mer 参考组覆盖 |
| RNA suite 路径选择与装配 | `mdna/rna_fragments.py` | 可组合内部库与端部库；端点化学态、重原子清单、开放端口与坐标/键图经检查；不处理整链优化或缺口闭合 |
| RNA 显式帧单链构建 API | `mdna.build_rna_chain_from_frames()`；`docs/guide/rna-path-building.md` | 输入目标基帧和显式限值，输出重原子装配及可复现诊断报告；当前不生成互补链或推断中心线朝向 |
| RNA 双锚短缺口原型 | `mdna.close_rna_gap_from_anchors()`；`docs/guide/rna-gap-closure.md`；`scripts/rna_pilot/evaluate_rna_gap_closure_loo.py`；`artifacts/rna_pilot/gap_benchmarks/4u3r_A_CGU_single_residue.json` | 内部 suite 确定性有界枚举，支持多候选、锚原子/端点硬限值、预算状态和可选环境重原子距离粗筛；4U3R 条目留一测试。仅覆盖标准 RNA 单链与当前 suite 数据 |
| RNA 缺口复算指南 | `docs/guide/rna-gap-closure.md` | 说明输入合同、搜索状态、调用方需保留原锚坐标的集成方法和当前验证边界 |
| 本地 DNA suite 上下文审计 | `scripts/gap_benchmarks/audit_1kx5_dna_contexts.py`、`artifacts/gap_benchmarks/1kx5_dna_contexts.json` | 可复算 1KX5 作者链 I/J 的标准 DNA 相邻上下文、来源 SHA-256 和 `O3'–P` 距离；每链覆盖 15/16 种二核苷酸，`CG` 缺失。 |
| DNA suite 路径装配与导出 | `mdna.DNAFragmentLibrary.assemble_suite_path()`、`DNAFragmentAssembly`；`docs/guide/dna-suite-paths.md` | 按共享原子位移和来源键长变化硬限值合并 1KX5 suite，输出 MDTraj/PDB，并在同源来源回归中恢复两条跨残基 `O3'–P` 键；两端仍为开放端口 |
| DNA 单残基双锚闭合原型 | `mdna.close_dna_gap_from_anchors()`；`docs/guide/dna-gap-closure.md`；`scripts/gap_benchmarks/evaluate_1bna_dna_gap_loo.py`；`artifacts/gap_benchmarks/1bna_dna_gap_loo.json` | A/C/G/T 单残基缺口、两段相邻 suite 的有界枚举。1BNA 条目留出四个双链窗口默认均无单链闭合候选；环境碰撞、缺失碱基对几何和跨来源正例仍未验证 |
| DNA 来源内缺口迁移诊断 | `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer.py`；`artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer.json` | 1KX5 `TCA` 中间位点遮蔽、排除目标两条 suite；严格限值 0 解，放宽共享原子/来源键长限值后 2 解。搜索后报告碱基、糖/磷酸分组 RMSD。仅同条目协议诊断，不能作为结构验收 |
| 1KX5 DNA 间隔缺口面板 | `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer_panel.py`；`artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer_panel.json` | 9 个间隔窗口；除目标两条 suite 的精确留出外，逐窗另跑排除另一链相同残基编号 suite 的拷贝留出。唯一严格闭合因排除对应链模板而消失，直接显示同条目模板泄漏；不是独立家族验收 |
| 1BNA→1KX5 跨条目 DNA 缺口面板 | `scripts/gap_benchmarks/evaluate_1bna_to_1kx5_dna_gap_panel.py`；`artifacts/gap_benchmarks/1bna_to_1kx5_dna_gap_panel.json` | 1BNA 库覆盖 7/16 种上下文；9 个 1KX5 目标窗中 2 个上下文可搜索，严格和探索运行均无解。分项锚/姿态残差显示早期几何不匹配；单目标条目失败案例，不是泛化验收 |
| 3SV3 DNA suite 来源 | `mdna/atomic/artificial_basepair/3sv3.pdb`；`artifacts/gap_benchmarks/3sv3_dna_suites.json` | 17 个标准 DNA 内部 suite、8 种上下文；来源为含人工碱基对的聚合酶结合结构，只代表该结构环境中的观测片段 |
| 1BNA+3SV3→1KX5 扩展库面板 | `scripts/gap_benchmarks/evaluate_1bna_to_1kx5_dna_gap_panel.py`；`artifacts/gap_benchmarks/1bna_3sv3_to_1kx5_dna_gap_panel.json` | 35 个 suite、13/16 种上下文；9 窗中 6 窗可搜索且无候选、3 窗因上下文缺失拒绝。3SV3/4C8M 属相近聚合酶体系，不是两个独立家族 |
| 119D 来源与四来源 DNA 面板 | `artifacts/gap_benchmarks/README.md`、`119d_source.pdb`、`119d_dna_suites.json`、`1bna_3sv3_1wqy_119d_to_1kx5_dna_gap_panel.json` | 119D 增加 AG/CT；四源库 67 个 suite、16/16 上下文，1KX5 九窗全部可搜索，但无闭合候选。仅覆盖和软件诊断，不作家族泛化验收 |
| DNA 全锚刚体拟合诊断 | `scripts/gap_benchmarks/diagnose_dna_anchor_fit_modes.py`、`artifacts/gap_benchmarks/dna_anchor_fit_comparison.json` | 164 对模板组合的锚点基帧/全锚拟合比较；全锚 fit 降低锚残差，但没有候选通过中间帧与共享残基几何门槛 |
| Amber14 固定锚局部最小化后端探针 | `scripts/gap_benchmarks/probe_amber_anchor_restraints.py` | WSL `md-env` 对 119D DNA 的一个 DT 残基作局部最小化；728 个其他粒子漂移为 0。100 次迭代仅移动目标重原子最多 0.000189 nm，势能上升 3.686 kJ/mol；固定随机种子后重复运行完全一致。确认可执行但尚未证明是有效优化；不评价缺口闭合 |

| 1WQY DNA 来源与三来源面板 | `artifacts/gap_benchmarks/README.md`、`1wqy_source.pdb`、`1wqy_dna_suites.json`、`1bna_3sv3_1wqy_to_1kx5_dna_gap_panel.json` | 14 个 1WQY 内部 suite；三源 49 个 suite、14/16 上下文；7/9 窗进入搜索但严格与探索流程均无候选，2 窗上下文不足。单一晶体条目，不是家族盲测 |
| DNA 候选留出来源 | `mdna/atomic/ddd/1bna.pdb`、`artifacts/gap_benchmarks/1bna_dna_suites.json` | 18 个内部 suite、7 种二核苷酸上下文；已用于遮蔽缺口坐标的条目留出搜索。单一 PDB 不是独立家族基准，当前没有跨来源成功候选 |
| 本地 DNA suite 坐标集 | `scripts/gap_benchmarks/extract_1kx5_dna_suites.py`、`artifacts/gap_benchmarks/1kx5_dna_suites.json` | 从 1KX5 两条 DNA 链提取 288 个内部实验二核苷酸 suite，覆盖 15/16 种序列上下文；包含与 `ReferenceBase` 对照的局部帧、来源坐标、注册 DNA 原子键图和文件哈希。所有数据来自同一核小体结构家族，不能作为独立泛化或盲测证据 |
| 同序列 RNA 离子参考组 | `artifacts/rna_pilot/reference/ion_series/`、`scripts/rna_pilot/audit_ion_series.py`、`scripts/rna_pilot/compare_ion_series_geometry.py` | 六种离子条件坐标/报告/地图系数和 SHA-256；X3DNA 文献参数与探索性质心/PCA指标分开保存；尚未对 MDNA 输出做地图拟合 |
| DNA 模拟与参数 | `mdna/simulate/` | Monte Carlo 模块和 DNA 刚性参数数据 |
| 文档及教程数据 | `docs/` | 项目说明、指南、API 和 Jupyter notebooks；`docs/notebooks/data/filament_minimal/` 是教程示例数据 |
| 测试和夹具 | `tests/` | 当前测试文件及 `tests/data/` 示例输入 |
| 已生成的网站 | `site/` | 文档站点构建输出；追踪内容时优先检查 `docs/` 和源码 |

公开仓库：用户 fork [`Milucoloryn/mdna`](https://github.com/Milucoloryn/mdna)；论文所列项目上游为 [`Heezch/mdna`](https://github.com/Heezch/mdna)。2026-10-26 在线核对时，两个仓库的 `main` 均指向上列提交。后续需以新的 Git 状态刷新此判断。

## 项目目标与背景

MDNA 原论文将软件定位为 dsDNA 结构的生成、编辑和分析工具，主要面向分子模拟准备。论文描述的默认结构为无热涨落的 B-DNA；构建默认沿曲线以 0.34 nm 间距放置碱基对帧，每圈 10.5 bp；可选 Monte Carlo 最小化使用 DNA 弹性模型。论文指出当前版本缺少专门的 ssDNA 和 RNA 生成模块，并将 RNA、杂交结构支持列为后续改进方向。[MDNA 原论文，Nucleic Acids Research 54(10), gkag549](https://doi.org/10.1093/nar/gkag549)

用户提供的项目背景：曾使用 MDNA 为 OneDep 条目构建双链 DNA 模型，并认为当时模型尚不成熟。本次没有查验该条目、原始模型、提交记录或当前 OneDep 状态；此信息只作为用户提供的背景，不是本次核查结论。

## 当前实现路径

1. `mdna/nucleic.py:53-129` 中的 `make()` 接收序列、控制点、拓扑和扭转相关参数，并建立 `SplineFrames`。函数签名没有聚合物化学类型参数。
2. `mdna/spline.py:77` 起的 `SplineFrames` 生成沿样条的参考帧；文档与论文说明当前默认间距和螺旋设置针对 B-DNA。
3. `mdna/generators.py` 中的 `SequenceGenerator` 从 `mdna/chemistry.py` 读取模板文件键、组件名、输出残基名和互补关系。生成器复制模板内部键图，再添加相邻核苷酸的 `O3'–P` 键。13 个已登记代码的 4-bp 生成路径已在 WSL `dip2` 中核对。独立化学层还包括 CCD RNA A/C/G/U 定义、16 条 RNA 3′→5′链接及线性聚合物图编译；这些尚未接入 `SequenceGenerator`。RNA 单链显式帧构建使用独立的 `RNAFragmentLibrary`，入口见 `mdna.build_rna_chain_from_frames()`。
4. 同文件 `mdna/generators.py:232` 起的 `StructureGenerator` 把模板原子放入生成的参考帧，产生原子级 MDTraj 轨迹；`mdna/nucleic.py` 的 `Nucleic` 对象持有序列、帧和轨迹。
5. `mdna/geometry.py:10-22, 24` 起的 `ReferenceBase`、`NucleicFrames` 基于核碱基环原子建立参考帧。`mdna/analysis.py:395-405` 的扭转分析明确选择 `DA/DC/DG/DT` 残基；RNA 的分析适用性尚未建立。
6. `mdna/minimizer.py` 和 `mdna/simulate/` 提供 DNA 面向的最小化和 Monte Carlo 功能。现有刚性参数和模拟路径没有经过 RNA 参数化验证。

### 路径与连接入口的静态审计

`SplineFrames` 默认按 0.34 nm 采样，并按 10.5 bp/turn 扭转参考帧。`StructureGenerator` 假设两条反平行配对链，并用 `zip` 逐项放置帧。代码尚未检查帧数与 base-pair 对数是否相等，因此长度不匹配时存在静默截断风险。

`Extender` 以既有双链帧作线性延长，并保存 `shape` 参数；当前构造逻辑没有读取该参数。延长长度仍使用 0.34 nm。`Connector` 根据 B-DNA 参数估算双链连接段。2026-11-03 已修正默认直线路径：采样间距取两端原点距离除以锚帧间隔数，初始相位继承上游帧，端点重合时明确失败。旋转末端回归确认首尾原点保留，三个间隔均为 0.667 nm，首步扭转为 34.286°。该行为只验证帧路径几何；`Connector` 仍不约束下游方向、原子端口共价距离或环境冲突，用户控制点分支仍固定使用 0.34 nm。

这些旧接口没有表达单链化学、原子连接端口、多构象候选或求解失败分类，因此不能承担通用核酸缺口求解。DNA 原子级双锚闭合仍须独立实现和验收。

### `U` 和 RNA 化学的证据边界

`docs/guide/noncanonical.md` 旧版把 `U` 说明为 RNA 掺入。HDF5 直接审计显示，`BDNA_U.h5` 的组件名为 `U`，有 `C2'` 而无 `O2'`；坐标为一帧 19 原子，符合缺少 2′-氧的脱氧模板，不能表示标准 RNA U。

RCSB CCD A/C/G/U 原始单体记录的只读审计已复跑，四者均为 `RNA LINKING`，`O2'`、理想坐标和内部键端点齐全；SHA-256 与本地 manifest 一致。CCD 组件包含端基/离去相关原子，不能直接用作聚合物内部残基。4U3R 观察到的 5′-OH 首残基、内部 `O3'–P` 连接和 3′-OH 末残基状态，以及当前仍缺的转化规则，见 `DESIGN.md`“CCD 单体到 RNA 聚合物残基的连接态转换”。

默认 Python 不含 `h5py`，但本机 Phenix Python 可以读取 HDF5。将 16 个 `BDNA_*.h5` 文件与同名 PDB 的原子名和坐标逐一比对后，配对文件原子集合一致，坐标换算后 RMSD 约为 0.0005 Å。该结果证明打包副本互相对应，不证明多数模板的原始来源或模型正确性。所有审计模板都没有 `O2'`；`CM/GM` 两个拓扑没有任何内部键记录。

Hachimoji 标签问题已在本地源码中修正：注册表把 B 映射到 `IGU` 与 `BDNA_P.h5`，S 映射到 `JSP` 与 `BDNA_Z.h5`，Z 映射到 `1W5` 与 `BDNA_S.h5`，P 映射到 `1WA` 与 `BDNA_B.h5`。生成、突变和 `Nucleic` 共用这份映射。WSL 中 13 个已登记代码的构建输出身份与模板键图一致；B:S 互补突变后两侧的键图也与模板一致。

## 文献调研：对设计的约束

- MDNA 原论文提供了当前软件范围和默认值的直接说明，也明确提出 RNA / ssDNA 生成模块是尚待补足的能力。该论文支持“以 DNA 软件为基线做扩展”的项目定位，不支持现有代码已经通过 RNA 验证。[原文](https://doi.org/10.1093/nar/gkag549)
- Broyde 与 Hingerty 计算了多种序列的 RNA 单链、双链和 RNA–DNA 杂交体构象，指出 A 型 RNA 几何具有序列依赖性；论文将 RNA 相对 DNA 的较大残基升高与容纳 2′-OH 联系起来。该结果支持把糖化学与几何一起处理，不能只替换碱基字母或残基标签。[Nucleic Acids Research 5(8), 2729–2742 (1978)](https://doi.org/10.1093/nar/5.8.2729)
- Liebl 等人比较 dsDNA 和 dsRNA 的分子动力学行为，展示了螺旋扭转、轴向升高及碱基对倾斜之间的耦合，并将其与序列和螺旋拓扑联系起来。文中 32.5° 扭转、2.6 Å 升高等是特定 RNA 构建/模型中的起始参数，不应被转写成适用于所有序列和条件的普适常数。[Nucleic Acids Research 43(21), 10143–10156 (2015)](https://doi.org/10.1093/nar/gkv1028)

因此阶段 2 应先定义“模板与局部化学合同”，再决定可配置的起始螺旋参数。试点应报告所选实验结构或建模参数的来源、序列、条件和局部几何；若采用理想 A 型初始构象，应明确其为初始化假设，而不是实验验收结论。

## 建议的数据模型

把核苷酸的聚合物化学与碱基身份分开。每个核苷酸或每条链至少需要描述：

- 聚合物化学：脱氧核糖 DNA、核糖 RNA，或明确列出的修饰化学；
- 碱基身份：A/C/G/T/U 或有来源的扩展碱基；
- 可追溯的模板结构、原子名/元素、标准残基名和局部键定义；
- 用于核碱基参考帧拟合的锚原子；
- 链方向、配对关系、残基对应关系和端基状态；
- 使用的结构构建参数及来源。

接口候选是 `mdna.make(..., chemistry="RNA")`，并保持既有调用的 DNA 含义。该签名尚未实现或由 API 设计审查确定。独立 API `mdna.build_rna_chain_from_frames()` 已用有来源的内部/端部 suite 构建有限覆盖的单链重原子模型。化学层还按 5′/3′端和内部连接状态派生原子/键图；下一步应扩展独立来源的 RNA 聚合物构象，定义逐链化学、完整碱基对姿态和路径帧，再构建标准配对 dsRNA 试点。

## 首个试点与验收

**目标结构：** 标准线性 8 bp dsRNA，sense 链 5′-GCAUCGUA-3′，antisense 链 5′-UACGAUGC-3′。先确认调用语法能够无歧义表达两条链及其方向。

**阶段 2 前置交付：**

1. 为 A/C/G/U 选择有可复核来源的 RNA 模板或标准参考结构；记录结构 ID、链/残基选择、构象、缺失原子处理和许可/来源。
2. 逐项核对核糖原子（至少含 `O2'`）、元素、糖环、碱基锚点、端基、磷酸二酯连接和用于 MDTraj 的键定义；形成 DNA/RNA 对照表。
3. 明确默认螺旋初始化参数的来源与单位；参数应可显式覆盖，不把单一理想参数当作序列普适解。
4. 给出 API 样例和互补/链方向规则，并列明不支持化学类型的报错行为。

**阶段 3 软件验收：**

1. DNA 原有调用和拓扑保持兼容，并有针对性比较结果；
2. RNA 构建产生两条方向相反、配对关系可复核的链；
3. A/C/G/U 的每个 RNA 模板都含标准核糖所需的 `O2'`，残基命名与所选输出规范一致，糖化学可与 DNA 对照区分；
4. 核查原子数/元素、糖环构象、局部键长键角、`O3'–P` 连续性、链末端和文件写出/重载；
5. 独立比较双螺旋几何参数，并记录工具、输入、阈值、结果和失败项。阈值在确定模板与评估方法后制定，不在当前阶段臆造；
6. 软件和局部几何检查只支持其覆盖范围内的结论。实验密度拟合、与目标实验结构的一致性、力场适用性和 OneDep 采纳需要各自独立证据。

**首轮不含：** DNA–RNA 杂交链、非 Watson–Crick 配对、bulge/分支、修饰核苷酸、RNA 折叠、轨迹模拟、RNA Monte Carlo 最小化和 OneDep 提交。

## 当前状态与缺口

阶段设计见 `DESIGN.md`，阶段安排见 `PLAN.md`。2026-11-10 WSL 全套回归为 159 passed、2 条 PyLk 回退警告。DNA Connector 回归、1KX5 来源审计、288 个 DNA suite 和显式帧路径筛选见最新 `PROGRESS.md` 条目。内部库含 60 个片段，覆盖 4/16 种标准二核苷酸；端部库含 24 个片段，只覆盖 5′ `UC` 和 3′ `GA`。同序列迁移评估含 24 个案例、240 个候选；该结构组仍不能代表独立 RNA 家族。`mdna.build_rna_chain_from_frames()` 可从显式逐残基姿态构建已覆盖的单链片段。`mdna.close_rna_gap_from_anchors()` 已提供单残基 RNA 短缺口的确定性有界搜索和可选统一距离环境粗筛；4U3R `CGU` 条目留一穷尽 220 次放置后得到 33 个闭合候选。仅检查目标链外 208 个重原子且阈值为 1.5 Å 时，0 个候选因环境距离被拒绝，最佳跨链距离为 2.610 Å；最佳缺失 G 重原子 RMSD 为 0.183 Å。保留原锚坐标回填后的两条 `O3'–P` 距离为 1.616 Å 和 1.564 Å。模板仍来自同一 8-mer 离子条件结构组，不能称独立盲测。当前 RNA API 不从中心线推断碱基帧或生成互补链；现有环境粗筛不是元素特异非键验收，且未覆盖目标链其余残基。求解器不执行扭转优化；DNA 单残基搜索原型已实现，但 1BNA 默认阈值留出尚无候选。Amber14/GBn2 局部最小化探针确认固定坐标不漂移且随机种子可复现，但当前优化幅度很小、势能略升；后端尚未准入缺口求解器。`mdna.make()` RNA 模式、独立构象泛化、互补双股、整链几何/密度评价、参数化模拟和 OneDep 验收仍待完成。未运行 MD。

| 项目 | 状态 |
|---|---|
| Fork 接入与代码架构静态盘点 | 已完成；当前工作树的注册模板生成和突变路径有针对性运行核查 |
| fork 与上游 `main` 的当前提交比对 | 已核查；相同 SHA `8fa36bfd…` |
| MDNA 原论文和 RNA 几何原始研究 | 已查阅；见上方文献 |
| HDF5/PDB 模板文件一致性盘点 | 已完成文件层核对；16 对原子集合相同、坐标 RMSD 约 0.0005 Å；原始来源多数未知 |
| RNA 参考结构组 | 六个同序列条目坐标、wwPDB 报告、2Fo-Fc/Fo-Fc 系数已归档；哈希匹配、链序列一致、`O2'` 完整，Gemmi map 网格转换成功；4U3L/4U3P 的 B:G7 backbone outlier 已记录 |
| Coot 标准 RNA 初始模型生成 | 已生成理想 A-form 起始模型；与 4U3R 链 A 共同重原子叠合 RMSD 为 1.688 Å，限于描述性坐标比较 |
| 化学组件、端基与序列拓扑 | DNA 旧模板适配器、CCD RNA A/C/G/U、16 条连接、端基派生和线性 RNA 图编译已实现；RNA 专项测试 24 passed、2 warnings |
| 路径姿态输入合同 | 目标帧形状、坐标有限性、帧数与序列长度、正交归一及右手系均有检查；专项测试 6 passed、2 warnings |
| 双链参考帧与局部 helical 参数 | `NucleicFrames` 检查选中链索引和等长条件；RNA 原型得到 8 个有限碱基对帧。几何专项测试 11 passed；helical rise/twist 与六个 X3DNA 文献均值的最大偏差为 0.018 Å 和 0.179°；单碱基对输出空 helical 步数组；step Rise/Twist 独立输出 |
| RNA suite 路径与内部片段装配 | 已实现逐位覆盖检查、动态规划选择和硬残差筛选；装配核对来源 suite 原子/键图、共享原子坐标和键长漂移，不作坐标平均。4U3L chain A 连续 4 残基 CGUA 的内部片段，以及含两个端羟基的 8 残基 `UCGUACGA` 同源回放均通过软件检查。端部/内部组合只覆盖本结构来源和 `UC`/`GA` 端部，不能视为盲测 |
| RNA 端基局部几何审计 | `audit_terminal_geometry.py` 对六个参考结构的 12 个 5′ 与 12 个 3′ 链端，比较同链最近同碱基内部残基；键长差中位数 ≤0.0026 Å，键角差中位数 ≤0.310°。只描述选定局部几何，不验证端基坐标转移或氢位置 |
| RNA 端部 suite 及条件迁移评估 | 24 个 suite 按 CCD 端基态通过重原子清单/键图检查；只覆盖 5′ `UC`/3′ `GA`。条目留一包含 24 案例、240 候选；下游姿态为留出结构真值，因此不能视为盲测或通用序列验收 |
| RNA 片段输出 | 内部 suite 装配结果可转 MDTraj、写 PDB 并保留显式键图；4U3L chain A 4 残基实例的 PDB 往返测试覆盖原子、坐标和键数。该结构是开放端口的内部片段 |
| 完整 RNA 聚合物坐标和路径构建 | 内部和端部 suite 已接入可调用的单股核酸坐标候选与重原子装配，但只通过 4U3L 同源来源的 8-mer 回放。未实现 `mdna.make()` RNA API 或互补双股结构生成；无盲测泛化、整链键角/糖环/碰撞与密度验收 |
| RNA 参考帧提取 | 现有 `NucleicFrames` 可从理想 Coot dsRNA 原型提取 8 个有限碱基对帧；helical 参数定义已与六个文献均值交叉核验；尚未验证标准配对分类 |
| MDNA 内部 RNA 路径构建和缺口闭合 | 显式帧单链构建已实现；单残基 RNA 锚定闭合有初始搜索及统一距离环境粗筛。DNA 单残基搜索原型已实现但 1BNA 默认留出无候选；元素特异/全链非键筛查和独立结构家族验证待实现 |
| RNA 参数化模拟与科学验收 | 不在当前阶段；尚无证据 |
| 项目测试套件 | 用户已于 2026-10-30 授权完整软件工作所需的测试新增/修改；2026-11-10 WSL 全套回归为 159 passed、2 条 PyLk 回退警告，见 `PROGRESS.md` |

## 继续工作的顺序

1. 端部与内部 suite 已进入同一候选/装配流程，并通过 4U3L chain A `UCGUACGA` 同源来源回放。端部覆盖仍只有 5′ `UC` 和 3′ `GA`；该回放不能证明跨来源或跨序列迁移。先扩展带独立结构来源的二核苷酸和端部覆盖，再建立留出条目与结构家族隔离的验证集；未覆盖项继续明确拒绝。
   WSL `Ubuntu-22.04` 的 `dip2` 与 Conda `base` 中均未发现 `x3dna-dssr`、`find_pair` 或 `analyze` 命令；未安装工具。先查明本机现有 Coot/Phenix 可调用接口是否能提供标准配对与 helical 参数，若不能，再决定是否引入独立工具。
2. 端部重原子图来自 CCD 派生态；PDB/mmCIF 输出必须标明省略氢坐标。不得为 `HO5'` 伪造坐标，不复用缺少 `O2'` 的脱氧 U 模板。
3. `build_rna_chain_from_frames()` 已为显式碱基姿态提供单链构建入口。下一步扩展独立来源的suite覆盖，并实现互补双股姿态/路径输入；分别验证拓扑、局部几何、参考结构差异和密度支持。验证数据须与片段发现/拟合集隔离。
4. RNA 单残基内部 suite 搜索和统一距离环境粗筛已有原型，详见 `docs/guide/rna-gap-closure.md`。DNA 1KX5 间隔面板显示，精确 suite 排除仍会泄漏同条目另一链相同残基编号的构象；唯一严格闭合正是使用这类拷贝，移除后无解。放宽阈值的 `TCA` 候选偏差主要落在糖/磷酸组（RMSD 0.428 Å，高于碱基组 0.274 Å），但单例不能代表普遍误差来源。下一步先寻找/接入不属于 1KX5 核小体家族的 DNA suite 来源，并保持 1BNA 作为条目留出；随后分解多窗口锚形状、局部帧和端口扭转误差，再决定锚固定柔性/联合双链求解。当前 RNA/DNA 搜索均为确定性 suite 枚举，不做内部坐标优化；环境筛选也未达到元素特异非键验收。`mdna.make()` RNA 模式和互补双股路径仍待实现。
5. 缺口基准需覆盖 DNA 和标准 RNA，并加入无解、多解、未知化学、缺失构象数据及朝向信息不足案例。按 PDB 条目/结构家族隔离模板和盲测集，遮蔽真值坐标直到候选完成。当前 4U3R 案例排除了整个目标 PDB 条目，但剩余模板仍来自同一 8-mer 离子条件结构组，因此不是独立结构家族盲测。DNA 1BNA 条目留出已按模板排除目标条目、遮蔽缺失残基坐标并记录模型候选配对筛查；四个窗口在默认限值下没有闭合候选。该评估仍是单一目标 PDB，模板与目标也非正式结构家族隔离。闭合结果继续分软件行为、局部化学几何、整结构冲突和实验支持四层。
6. MD 只在目标几何问题明确且目标化学有适用参数时评估。结构构建和双锚闭合不以 MD 作为前置步骤。

## 参考文献

1. van Heesch T, Skoruppa E, Bolhuis PG, Schiessel H, Vreede J. MDNA: a software module for DNA structure generation and analysis. *Nucleic Acids Research*. 2026;54(10):gkag549. [doi:10.1093/nar/gkag549](https://doi.org/10.1093/nar/gkag549)
2. Broyde S, Hingerty B. ‘A’ forms of RNAs in single strands, duplexes and RNA-DNA hybrids. *Nucleic Acids Research*. 1978;5(8):2729–2742. [doi:10.1093/nar/5.8.2729](https://doi.org/10.1093/nar/5.8.2729)
3. Liebl K, Drsata T, Lankas F, et al. Explaining the striking difference in twist-stretch coupling between DNA and RNA: A comparative molecular dynamics analysis. *Nucleic Acids Research*. 2015;43(21):10143–10156. [doi:10.1093/nar/gkv1028](https://doi.org/10.1093/nar/gkv1028)






