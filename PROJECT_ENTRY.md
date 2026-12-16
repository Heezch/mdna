# MDNA 项目入口

## 推荐阅读顺序

新接手者先读 [`HANDOFF.md`](HANDOFF.md) 获取学术背景、项目文件位置和现有证据；再读 [`DESIGN.md`](DESIGN.md) 了解目标架构，结合 [`PLAN.md`](PLAN.md) 与 [`PROGRESS.md`](PROGRESS.md) 判断阶段和下一步。

## 目标

本项目维护用户 fork 的 MDNA 代码，目标是为有明确化学定义的核酸提供沿给定三维路径构建和补齐锚定缺口的能力，并逐步扩展分析与模拟。架构按可注册化学、拓扑和约束组织；未定义或无验证资料的化学必须明确报不支持。先以标准 dsRNA 完成第一个功能原型，再扩展到杂交链、修饰核苷酸和指定 XNA。

用户此前用 MDNA 为 OneDep 条目构建过双链 DNA 模型，并认为当时的模型尚不成熟。该背景来自用户说明；本次没有核查历史条目、模型或 OneDep 状态。

## 仓库基线

- 本地目录：`E:\workspaces\mdna`
- 用户 fork：[`Milucoloryn/mdna`](https://github.com/Milucoloryn/mdna)
- 上游仓库：[`Heezch/mdna`](https://github.com/Heezch/mdna)
- 初始分支：`main`，跟踪 `origin/main`
- 初始提交：`8fa36bfd9876c23ac76372b2a5b3a7900cc40579`（2026-06-02，`Add links to MDTraj and OpenMM in README`）
- 初始化时 Git 工作树干净。GitHub 仓库元数据确认该公开仓库是 `Heezch/mdna` 的 fork，默认分支为 `main`。
- 2026-10-26 在线核对：用户 fork 与上游 `main` 均仍指向此 SHA。随后工作树新增化学注册表、RNA 原型材料及项目记录，并修改生成、突变、核酸对象和工具模块。13 个注册代码及 B:S 互补突变已在 WSL 运行核对；未运行项目测试套件。
- 本文记录代码本地基线；最新核查和交接入口见 `HANDOFF.md`、`PROGRESS.md`。

## 当前代码路径

1. `mdna.make()` 建立样条参考帧，再交给 `StructureGenerator` 放置核酸原子。当前接口没有 DNA/RNA 化学类型参数；默认螺旋设置为每碱基对间距 `0.34 nm`、每圈 `10.5 bp`（`mdna/nucleic.py:53-124`、`mdna/spline.py` 的 `SplineFrames` 默认值）。
2. `SequenceGenerator` 从 `mdna/chemistry.py` 读取互补关系、HDF5 文件键、模板组件名和输出残基名。化学层含 13 个 DNA 模板适配器、RCSB CCD A/C/G/U 组件、16 条 RNA 3′→5′连接、`derive_rna_component_state()` 端基派生和 `compile_rna_polymer_sequence()` 线性 RNA 化学图。该 RNA 图尚未接入 `SequenceGenerator` 或 `mdna.make()`，也不拼接空间坐标；5′-OH 新增的 `HO5'` 仍缺坐标。13 个 DNA 注册代码的 4-bp 内存构建已核对；这些证据不等于空间几何或实验符合度验证。
3. `NucleicFrames` 和 `ReferenceBase` 依据碱基环原子识别碱基、拟合参考帧；现有参考库按 `BDNA_*` 模板名加载（`mdna/geometry.py`）。`NucleicFrames.helical_params` 单独提供局部 helical rise/twist，原有 `step_params` 则保留 base-pair-step Rise/Twist。两者不能混用；helical 均值已在六个标准 RNA 参考上与 X3DNA 文献交叉核验。
4. `mdna.build_rna_chain_from_frames()` 对显式碱基帧执行 suite 路径选择和单链重原子装配；`RNAFragmentLibrary` 按内部态或 5′/3′端部化学态筛选来源片段。调用者必须提供帧和五项残差/装配限值，并显式选择是否要求端部 suite。4U3L chain A 连续 `UCGUACGA` 同源回放可输出带 5′/3′-OH 状态的 8 残基 MDTraj/PDB 模型及包含输入帧哈希、来源哈希、suite ID 和限值的 JSON 报告。该回放只验证软件组合与同源来源回放。端部只覆盖 5′ `UC` 和 3′ `GA`，内部库覆盖 4/16 种标准二核苷酸。`mdna.close_rna_gap_from_anchors()` 另提供标准 RNA 短缺口原型；该算法不扩展 `build_rna_chain_from_frames()` 的输入能力，也不生成互补双链。普适构象泛化和独立整链几何/密度验证仍未完成；标准 DNA 单残基闭合原型在 1BNA 默认阈值留出中未产生候选，不能视为已解决。
5. `DNAFragmentLibrary` 可校验来源数据、DNA 模板原子/键图和组件哈希；`select_suite_path()` 按调用方提供的单碱基姿态和显式限值选择多 suite 路径；`assemble_suite_path()` 在共享原子位移和来源键长变化限值内合并连续重原子链，并可导出 MDTraj/PDB。两端保持开放的 `P`/`O3'` 延续端口，不补端基。`close_dna_gap_from_anchors()` 另提供标准 DNA 单残基、双锚、单链 suite 枚举原型。1KX5 同源路径回归通过软件检查；1BNA 条目留出在默认限值下四个双链窗口均无单链闭合候选，暂不支持跨来源成功声明。环境碰撞和碱基配对几何尚未检查。指南见 `docs/guide/dna-suite-paths.md` 与 `docs/guide/dna-gap-closure.md`。
6. 突变模块和 `Nucleic` 使用同一互补/模板注册表。突变实现现从原始轨迹一次重建拓扑，避免多位点变更造成原子索引错位；WSL 中 B:S 互补突变的两套模板内部键均与模板完全一致，6 条链内 `O3'–P` 连接保留。DNA 扭转分析只选择 `DA/DC/DG/DT`（`mdna/analysis.py:388-398`）。模拟文档和参数也以双链 DNA 为目标。

## 核酸支持盘点

| 能力 | 当前证据 | 当前判断 |
|---|---|---|
| 标准 DNA 碱基 A/C/G/T | 注册表指向对应 `BDNA_A/C/G/T` 模板和 DA/DC/DG/DT 组件；4-bp 构建的残基名与单体内部键图均通过 MDTraj 运行核对 | 软件路径已运行核对；几何/科学质量仍需单独验收 |
| 标准 DNA 实验 suite 路径选择与重原子合并 | 1KX5 来源/化学合同校验、显式帧路径选择；`assemble_suite_path()` 按共享原子位移和来源键长变化硬限值合并；MDTraj/PDB 往返恢复拓扑连接。另从 1BNA、聚合酶结合 3SV3、标准双链 1WQY/119D 分别提取 18、17、14、18 条标准 DNA suite | 1KX5 同源来源内软件行为已验证；四源模板库共 67 suite、覆盖 16/16 上下文；跨条目搜索仍无闭合候选，尚无独立结构家族成功证据 |
| 标准 DNA 单残基双锚缺口 | `mdna.close_dna_gap_from_anchors()` 确定性枚举相邻两段 suite，固定锚点并检查端点姿态、共用残基、连接键和回填后来源键长；含预算状态与拒绝计数 | 四源全上下文库可搜索 1KX5 九个窗口，但严格默认、装配限值探索与早期门限敏感性均无候选；环境碰撞与配对几何未评估 |
| U 碱基 | `BDNA_U.h5` 内部残基名为 `U`，有 `C2'`、无 `O2'`；注册表只将其标为脱氧尿嘧啶类 DU | 不能用来表示标准 RNA U |
| 标准 RNA 组件、端基与连接图 | CCD A/C/G/U 数据、16 条 3′→5′连接、5′-OH/单磷酸/内部/3′-OH 状态及线性序列图均有实现和专项测试；端部 suite 含 5′ `UC` 与 3′ `GA` | 显式帧单链 suite 构建器可生成已覆盖序列的重原子链；氢坐标、其他序列构象、互补双股生成和整链独立科学验收仍缺 |
| 标准 RNA 单残基双锚缺口 | `mdna.close_rna_gap_from_anchors()` 在内部态 suite 库中确定性枚举路径，固定起止基帧/锚原子，输出候选、端点残差、锚位移、搜索状态和来源哈希；可按调用方阈值对缺失原子做环境重原子距离粗筛 | 首个原型仅覆盖库内标准 RNA 短缺口；4U3R 与模板源属同一序列结构组；现有评估仅排除目标链并以统一 1.5 Å 阈值检查其他链，未做元素特异范德华判定、目标链其余残基碰撞、扭转优化、密度评价或 DNA 闭合 |
| 其他碱基或修饰 | 注册表含 D/E/L/M 和 B/S/Z/P；CM/GM 未注册。13 个已注册代码的模板内部键图均与构建输出逐项相符 | 当前已注册模板的软件路径已运行；化学来源、配对规则和空间几何仍须逐项验证 |
| Hachimoji 字母 | 注册表将 B→IGU（`BDNA_P.h5`）、S→JSP（`BDNA_Z.h5`）、Z→1W5（`BDNA_S.h5`）、P→1WA（`BDNA_B.h5`） | 4-bp 构建输出身份及键图已核对；B:S 互补突变已核对；科学几何验证待做 |
| DNA–RNA 杂交链 | 生成器使用一条互补表和一套 `D{base}` 残基命名；未见每条链或每个残基的化学类型参数 | 当前接口没有明确表达能力 |
| dsRNA 几何分析与模拟 | `NucleicFrames` 可从标准 dsRNA 提取参考帧；新增 helical rise/twist 均值与六个 X3DNA 文献结果相符。默认生成间距 `0.34 nm`、每圈 `10.5 bp` 及 Monte Carlo 文档仍按 DNA 编写 | 有限的双链 RNA 分析可用；不能由此推断 RNA 构建、力学参数或模拟已支持 |

模板证据来自本地 Phenix Python 的 `h5py` 读取、Gemmi 对配对 PDB 的读取，以及对 16 个 HDF5/PDB 模板的原子名、残基身份和键数盘点。此检查核实了打包文件内部的一致性，不确定多数模板最初取自哪个实验条目，也不验证生成结构的科学质量。

CCD 单体到聚合物的适配性审计见 `scripts/rna_pilot/evaluate_ccd_to_polymer_fit.py` 和 `artifacts/rna_pilot/reference/ccd_to_polymer_fit.json`。该审计使用六个 8-mer RNA 参考，共拟合 96 个残基和 84 个相邻连接。碱基环拟合 RMSD 均值为 0.047 Å；糖/骨架均值为 2.854/5.147 Å；独立拟合所得 `O3'–P` 距离均值为 7.142 Å，对照实验距离均值为 1.606 Å。因此，化学图和 CCD 单体理想坐标尚不足以生成 RNA 聚合物坐标。

来源可追溯的内部 RNA suite 坐标库含 60 个片段，覆盖 4/16 种标准二核苷酸；端部 suite 库含 24 个片段，只覆盖 5′ `UC` 与 3′ `GA`。六个同序列条目的条件迁移评估含 24 个案例与 240 个候选；目标下游姿态取自留出结构，且各条目属于同一 8-mer，不能作为盲测或序列泛化证据。公开入口 `mdna.build_rna_chain_from_frames()` 接受 `(n,4,3)` 右手正交基帧、单位和显式残差限值，返回路径候选、装配对象及可序列化构建报告。`mdna.close_rna_gap_from_anchors()` 可从两个固定锚残基之间枚举内部 suite 候选，并限制搜索扩展数；可选接收具唯一 ID 的环境重原子，并按显式统一距离阈值拒绝严重重叠候选。4U3R chain A `CGU` 单缺口按 PDB 条目留一搜索 220 次放置后得到 33 个符合几何阈值的候选；在目标链排除、仅检查其他链 208 个重原子且统一阈值为 1.5 Å 时，环境拒绝数为 0。最佳候选缺失 G 的 23 个重原子全覆盖，原坐标系 RMSD 为 0.183 Å，最小跨链距离为 2.610 Å。保留原锚坐标回填后，两条 `O3'–P` 距离为 1.616 Å 和 1.564 Å，目标值为 1.607 Å 和 1.608 Å。模板来自同序列离子条件结构组，因此仅是条目留一局部几何验证，不是独立家族盲测或一般 RNA 泛化。仍缺全库二核苷酸覆盖、互补双股构建、完整非键冲突/密度验证、DNA 双锚闭合及参数化扭转优化。

## 最小扩展设计

更广的化学注册表、路径构建、缺口闭合、验证分层和外部工具适配方案见 [`DESIGN.md`](DESIGN.md)。

跨阶段实施规格见 [`docs/superpowers/specs/2026-10-27-nucleic-acid-path-and-gap-closure.md`](docs/superpowers/specs/2026-10-27-nucleic-acid-path-and-gap-closure.md)，第一项可执行任务见 [`docs/superpowers/plans/2026-10-27-mdna-chemistry-contract.md`](docs/superpowers/plans/2026-10-27-mdna-chemistry-contract.md)。A/C/G/U CCD 原文件及哈希清单见 [`artifacts/rna_pilot/reference/ccd/`](artifacts/rna_pilot/reference/ccd/)；用户于 2026-10-30 明确授权为软件完成工作新增和修改测试。化学/拓扑合同与端基派生、显式帧单链构建 API、首个 RNA 双锚 suite 搜索原型均已实现；缺口求解器新增调用方可控的重原子距离粗筛。`mdna.make()` RNA 模式、互补双股结构生成、全库覆盖、完整环境冲突/密度验证及独立结构家族验收仍待完成。

把**碱基身份**与**核糖/脱氧核糖及骨架化学**分开表示。内部每个核苷酸应有明确描述，至少包括：

- 聚合物化学类型：DNA 或 RNA；
- 碱基身份：A/C/G/T/U 或显式声明的扩展碱基；
- 有来源记录的原子模板、标准残基名、原子和键定义；
- 用于参考帧拟合的碱基锚原子；
- 互补配对规则，以及链方向和配准信息。

公共接口候选为 `mdna.make(..., chemistry="RNA")`，并保留既有调用的 DNA 默认含义。内部表示应允许逐链或逐残基指定化学类型，为后续杂交链和修饰链留下明确入口。碱基字母 `U`、模板文件名或链顺序都不能单独决定糖化学与配对关系。

RNA 构建还需有经核查的 RNA 原子模板和与之匹配的螺旋参数。模板处理要保留 `O2'`、核糖构象、`O3'–P` 连续性、端基和标准残基命名。DNA 专属的模拟参数、改造、分析需逐项声明适用化学类型；首个 RNA 试点不调用未经 RNA 参数化的 Monte Carlo 最小化。

## 首个试点

目标先采用 RCSB 4U3R 的标准 RNA 8-mer `UCGUACGA` 作为同序列参考候选。4U3R mmCIF 已在本地审计，Coot 理想 A-form 模型已与实验链 A 作描述性叠合比较；167 个共同重原子 RMSD 为 1.688 Å。该比较不代表密度拟合或科学验收，Coot 原型也不是 MDNA 内部生成器的结果。内部与端部 suite 现可经 `mdna.build_rna_chain_from_frames()` 组合为带端羟基态的重原子对象，并可导出 MDTraj/PDB 和 JSON 诊断。当前 4U3L 同源回放复用相同来源数据，不是独立结构验证。复现方法见 [`docs/guide/rna-path-building.md`](docs/guide/rna-path-building.md) 和 [`artifacts/rna_pilot/README.md`](artifacts/rna_pilot/README.md)。

实现阶段的可观察验收：

1. DNA 旧调用继续按既有默认生成，并与基线原子/拓扑行为回归比较。
2. RNA 调用显式声明 `chemistry="RNA"`，生成两条方向相反、配对关系可复核的链。
3. 四类核苷酸模板均含标准核糖 `O2'`，残基名按所选输出格式写为 RNA 名称；RNA 原子与 DNA 对照模板能区分糖化学。
4. 相邻 RNA 残基的 `O3'–P` 键、末端状态和坐标输出/重载结果可逐项检查。
5. RNA 几何参数由记录来源的参考结构或参数支持；键长、键角、糖环构象和骨架连续性使用独立检查。数值阈值须在选定模板和检查工具后确定，不从本计划虚构。
6. 单元或拓扑检查通过只证明软件行为与局部几何检查范围；结构科学接受、地图拟合、OneDep 验收需另有相应证据。

首个试点范围只含标准配对 dsRNA 的构建与本地化学/几何检查。杂交链、修饰核苷酸、bulge、非 Watson–Crick 配对、断链、替代构象、未知端基、轨迹模拟和 OneDep 提交留待后续明确范围。

## 证据入口

- README 与安装说明：`README.md`
- 构建架构：`docs/concepts/architecture.md`
- DNA 构建教程：`docs/guide/building.md`
- 非典型碱基、Hachimoji 映射问题和 U 的糖化学说明：`docs/guide/noncanonical.md`
- 生成主路径：`mdna/nucleic.py`、`mdna/generators.py`、`mdna/spline.py`
- 碱基帧和分析：`mdna/geometry.py`、`mdna/analysis.py`
- 模板：`mdna/atomic/bases/`
- 现有测试文件：`tests/test_abc.py`、`tests/test_rigid_parameters.py`、`tests/test_writhe_dlk.py`
- Coot RNA 原型复现：`scripts/rna_pilot/run_with_wincoot.ps1`；原型产物和限制：`artifacts/rna_pilot/README.md`
- 当前阶段和下一步：`PLAN.md`、`PROGRESS.md`



