# MDNA 进度记录

## 当前状态

- 核查日期：2026-11-03（Asia/Shanghai）。
- 长期目标：按本项目支持矩阵完成核酸化学合同、路径构建、双锚缺口闭合、验证与最终学术交接。结束标准是已声明能力均有相称的可复现证据，未支持输入被明确拒绝；不以“覆盖所有可能核酸”作为无证据承诺。当前 goal 面板有用户重新创建的 active 目标；每轮仍以项目状态文件和实际验证为准。
- 阶段：RNA 化学组件、端基派生、线性拓扑、路径输入合同、双链 RNA 帧提取、局部 helical 参数、单链 suite 路径与装配均有软件测试。`mdna.build_rna_chain_from_frames()` 可从显式基帧构建库覆盖的单链片段；`mdna.close_rna_gap_from_anchors()` 已提供内部态 suite 的标准 RNA 短缺口有界搜索原型。两个 API 都不推断中心线姿态或互补链。阶段定义见 `PLAN.md`。
- 当前结论：RNA 注册层含 CCD A/C/G/U 组件和 16 条标准 3′→5′链接；`compile_polymer_graph()` 支持显式组件/连接图，端基派生和序列图编译有专项测试。`RNAFragmentLibrary` 可按二核苷酸覆盖查询内部和端部 suite，将片段放入目标帧并计算下游残差；路径选择按硬限值和共享残基 RMSD 筛选，装配按共享原子位移和来源键长变化阈值去重并合并坐标/键记录，不做坐标平均。库含 60 条内部记录，覆盖 AC、CG、GU、UA；24 条端部记录只覆盖 5′ `UC` 和 3′ `GA`。4U3L 同源回放和 PDB 往返仅验证软件组合。4U3R `CGU` 单缺口按条目留一穷尽 220 次放置，得到 33 个通过闭合硬限值的候选，报告前 25 个；复算还对目标链外 208 个环境重原子做了统一 1.5 Å 距离粗筛，未拒绝候选，最佳候选最小跨链距离为 2.610 Å。首选候选对缺失 G 的 23 个重原子全覆盖，原坐标系 RMSD 为 0.183 Å；按保留的原始锚原子回填后，两个 `O3'–P` 距离为 1.616 Å、1.564 Å，目标值为 1.607 Å、1.608 Å。留出目标与允许模板同属 8-mer 离子条件结构组，不是独立结构家族验证。输出只含观测重原子，不生成羟基氢坐标。其余 12 种内部 suite、完整双链建模、元素特异和全链环境冲突/密度验证、DNA 闭合和独立结构家族盲测尚未完成。没有运行 MD。
- 执行规格：沿用 `PROJECT_ENTRY.md`、`PLAN.md`、`PROGRESS.md`、`DESIGN.md`、`HANDOFF.md` 和跨阶段规格。用户于 2026-10-30 明确授权全软件工作所需的测试修改；当前代码/数据变更见本轮续做记录。
- DNA 进展：修正 `Connector` 默认直线路径的平移采样距离和上游帧相位传递；旋转末端回归确认三段均匀间距和首步扭转。1KX5 数据集含 288 个内部 DNA suite，覆盖 15/16 个序列上下文；帧已逐碱基与 `ReferenceBase` 对照。`DNAFragmentLibrary` 可校验来源/化学合同、按显式姿态选路径、在共享原子和来源键长限值内合并重原子链并导出 MDTraj/PDB。另从本地 1BNA 提取 18 个内部 suite，覆盖 7 种上下文，作为尚未盲化的候选留出来源。DNA 双锚闭合、真实端基、环境冲突和独立家族验收仍未完成。

## 仓库证据

- 初始目录为空，没有已有文件或本地提交需要保留。
- `origin`：`https://github.com/Milucoloryn/mdna.git`；默认分支 `main`。
- 当前 HEAD：`8fa36bfd9876c23ac76372b2a5b3a7900cc40579`。
- 克隆完成时状态：`main...origin/main`，工作树干净；随后新增本项目入口、计划、进度、协作约定和交接文档，当前这些文件尚未跟踪。
- GitHub Connector 返回仓库为公开 fork，parent 为 `Heezch/mdna`；克隆的 `main` 树 SHA 与本地 HEAD 一致。
- 2026-10-26 在线核对：fork 和上游 `main` 的提交均为 `8fa36bfd9876c23ac76372b2a5b3a7900cc40579`。本地 MDNA 核心代码与远程 `main` 一致；项目记录、RNA 生成脚本和原型产物均为本地新增文件。
- 沙箱内首次克隆失败，错误为 `getaddrinfo() thread failed to start`；受控网络请求后克隆完成。

## 已检查证据

- 代码路径：`mdna.make()` → `SplineFrames` → `StructureGenerator` → `SequenceGenerator`；MDTraj 轨迹与拓扑存放在 `Nucleic` 对象。
- `SequenceGenerator` 从 `mdna/chemistry.py` 取得互补关系、模板文件键、组件身份和输出残基名；复制模板内键图后，再添加相邻残基的 `O3'–P` 键。13 个已注册代码的构建输出已核对；注册表不含 CM/GM，也没有 RNA 单体。
- `mdna.make()` 未提供核酸化学类型参数。样条默认帧间距为 `0.34 nm`、每圈 `10.5 bp`。
- 读取全部 16 个 `BDNA_*.h5` 模板：每个文件均为一个核苷酸、单帧 MDTraj HDF5，坐标单位 nm；同名 PDB 的原子集合一致，PDB/HDF5 坐标按单位换算的 RMSD 约 0.0005 Å。
- 所有审计模板均没有 `O2'`。`BDNA_U` 因此是脱氧尿嘧啶模板，不能作为标准 RNA U 的证据。`CM/GM` 两个 HDF5 的拓扑键数为 0；当前不得把这两个模板视为具有已定义内部键的可用构建模板。
- Hachimoji 数据映射已在注册表中修正：B→IGU/`BDNA_P.h5`，S→JSP/`BDNA_Z.h5`，Z→1W5/`BDNA_S.h5`，P→1WA/`BDNA_B.h5`。生成、突变与 `Nucleic` 共用此映射。13 个代码构建核验确认输出身份与模板键图相符；B:S 互补突变也通过键图检查。
- 以 RCSB 4U3R 作为 RNA 参考候选：本地 mmCIF 审计确认 1 模型、A/B 两条 8 nt `UCGUACGA` RNA 链、均含 `O2'`；解析分辨率 1.701 Å，条目标题标注 Co(II) 共结晶。每链 167 个重原子；全模型另有 3 个 `CO` 组分和 87 个水。14 个链内 `O3'–P` 距离为 1.6044–1.6089 Å。审计源码、JSON、输入哈希和局限见 `scripts/rna_pilot/audit_4u3r.py` 与 `artifacts/rna_pilot/reference/`。
- 从 RCSB CCD 官方单组件端点获取 A/C/G/U 原始 CIF，保存于 `artifacts/rna_pilot/reference/ccd/`。文件大小/哈希、组件原子/键计数写入 `manifest.json`。WSL `dip2` 的 Gemmi 0.7.5 静态解析确认：A/C/G/U 分别为 37/35/38/34 个原子及 39/36/40/35 条键；理想坐标均完整，四个组件均含 `O2'`。这只是 CCD 记录初审，不是聚合物模板、RNA 路径构建或几何科学验收。
- 新增 `scripts/rna_pilot/audit_ccd_components.py`，使用 Gemmi 解码 CIF 引号字段，检查组件 ID、原子、重原子、键端点、理想坐标、糖原子、端口和 SHA-256；WSL 运行通过并生成 `artifacts/rna_pilot/reference/ccd/audit.json`。该脚本是只读数据核查，不是项目测试套件。
- 扩展 `scripts/rna_pilot/audit_4u3r.py` 并在 WSL 重跑。4U3R 两条链首位 U 均有 `HO5'` 且无 `P`；末位 A 均有 `HO3'`；内部残基有 `P`、无 `OP3` 和末端羟基氢。wwPDB 将 `OP3` 记为核酸聚合物链接离去原子。新增观察写入 `reference/4U3R.audit.json`，说明注册表需显式表达连接态与 5′/3′端基态。
- 新增跨阶段架构规格和化学合同子计划，明确组件身份/连接/配对分层、完整姿态与中心线路径差异、双锚闭合候选和验证边界；详见 `docs/superpowers/specs/2026-10-27-nucleic-acid-path-and-gap-closure.md` 与 `docs/superpowers/plans/2026-10-27-mdna-chemistry-contract.md`。
- 实施边界：现有 `AGENTS.md` 明确写明本次不修改测试文件。上一轮自动审查拒绝同时改写 `AGENTS.md` 与新增测试的补丁。本轮仅新增测试文件再次遭拒；审查说明当前目标中“补齐自动化软件验证”的概括表述不足以覆盖该明确限制。没有通过其他路径重试，未改测试文件或生产化学代码。需用户直接明确授权新增/修改测试文件，之后才能按测试先行进入组件注册实现。
- 刚性帧按碱基环原子识别；DNA 扭转分析筛选 `DA/DC/DG/DT`。模拟文档按双链 DNA 说明。
- 原始测试文件为 `test_abc.py`、`test_rigid_parameters.py`、`test_writhe_dlk.py`；2026-10-30 新增 `tests/test_chemistry_registry.py`。当前全套回归为 56 passed、2 warnings，见本轮续做记录。
- 阅读 MDNA 原论文：软件面向 dsDNA，默认 B-DNA 构建和 DNA Monte Carlo 松弛；原文将 ssDNA、RNA 与杂交支持列为后续扩展方向。
- 查阅 RNA 构象原始研究：RNA 几何受序列和构象影响，2′-OH 与 DNA 存在化学和几何差异；文献中的单一数值仅作为特定建模条件下的参考。
- 新建 `HANDOFF.md`，汇总文件地图、代码路径、科学边界、文献和阶段 2/3 的交付与验收条件。
- 新建 `DESIGN.md`，定义可注册化学、连接拓扑、路径约束、缺口闭合、验证层次、skills 可复用模式和分阶段验收。
- 本机默认 Python 3.13.2：NumPy 2.2.2、SciPy 1.18.1、Gemmi 0.7.5 可导入；MDTraj、Biopython、OpenMM、h5py、PDBFixer 未安装于该解释器。
- 2026-10-27 本轮续做：WSL `Ubuntu-22.04` Conda `base` 已有 pytest 7.4.4、MDTraj、NumPy、SciPy；未安装依赖。运行仓库现有测试得到 `42 passed, 2 warnings in 30.46s`。两条警告为 PyLk Cython 实现未编译并回退至 Numba；没有测试失败。该结果只覆盖仓库原有测试，不覆盖新建的化学注册表、RNA 构建或缺口闭合行为。
- 2026-10-27 参考组审计：从 RCSB/wwPDB 归档获取六个同序列结构（4U3L、4U3O、4U3P、4U3R、4U47、4U78）的 mmCIF、完整验证 PDF 和 2Fo-Fc/Fo-Fc map coefficient CIF.gz，文件 URL/大小/SHA-256 记录于 `artifacts/rna_pilot/reference/ion_series/manifest.json`。新增 `scripts/rna_pilot/audit_ion_series.py`，在 WSL `dip2` / Gemmi 0.7.5 与 PyMuPDF 环境运行，生成 `audit.json`：全部清单哈希匹配；六条目各有两条 8 nt `UCGUACGA` 链且全含 `O2'`；十二份系数均成功转成有限密度网格。独立坐标计算的相邻 `O3'–P` 距离总范围 1.5946–1.6146 Å。官方报告均无 RNA pucker outlier、聚合物链断裂、RSRZ outlier、键长/键角 outlier；4U3L 和 4U3P 各有一个 backbone outlier，均为 chain B G7。报告 clashscore 分别为 6、4、4、0、2、0。报告结果是已存档模型的验证，不等于 MDNA 候选模型已通过密度验证。资料说明见该目录的 `README.md`；原始研究：[Schaffer et al. 2016](https://doi.org/10.3390/ijms17070988)。
- 2026-10-27 几何参数来源核对：Schaffer et al. 用 X3DNA 计算该六条目结构组的局部 helical rise/twist，报告 rise 2.40–2.59 Å、twist 35.0–36.0°（均值及标准差逐条保存在 `artifacts/rna_pilot/reference/ion_series/x3dna_published_parameters.json`）。六条目中 4U3O、4U78、4U47 是 Ca(II) 晶体再经其他离子浸泡，不能视为六种独立结晶环境。新增 `scripts/rna_pilot/compare_ion_series_geometry.py` 用明确但非标准的 PCA/碱基质心指标检视配对和中心线；其量不等同 X3DNA，暂不用于验收。该比较暴露了定义差异，后续验收应采用标准参数定义或先完成明确的算法交叉验证。
- 2026-10-27 缺口闭合方法调研与设计细化：查阅 Mak 2008 的 RNA 单核苷酸 R-representation 闭合、Mak et al. 2011 的任意长度 RNA 内部坐标逆运动学闭合，以及 Das & Baker 2010 的 RNA Stepwise Assembly。设计文件现将缺口流程分成候选生成、端点闭合、硬几何/冲突筛选和分项排序；锚点为硬约束，缺少势能时不报告能量优选，并把化学不支持、构象数据缺失、朝向信息不足、不可达、冲突淘汰和求解不收敛分开记录。该研究只形成方案，没有实现或运行闭合算法。
- 2026-10-27 路径信息量边界：补充区分完整残基姿态和仅中心线输入。中心线及切线不确定绕切线的转角；双链规则结构还需显式相位和适用的局部步进参数，单链、分支和折叠核酸需要自身的姿态/片段或接触约束。仅插值中心线不能作为完整核酸构象。
- 2026-10-27 项目文件更新：`DESIGN.md` 增加缺口求解器分层、可解性诊断、失败分类和首批验收矩阵；`PLAN.md` 细化阶段 4 的范围/输出/验收，并更新后续次序。以上均为设计变更。生产代码、测试文件、依赖环境和已有结构数据未在本轮改动；未运行 MD。
- 2026-10-27 文档检查：`git diff --check` 通过；STC `for-document` 检查 `DESIGN.md`、`PLAN.md`、`PROGRESS.md`、`HANDOFF.md` 均为 0 error，分别报告 25、20、26、18 条 warning。warning 含已有长句、状态措辞和词语建议，未据机器诊断批量改写历史内容。Git 提醒 `mdna/modify.py` 下次触碰时可能将 LF 转为 CRLF；本轮未改该文件。
- 2026-10-27 目标续做：WSL `Ubuntu-22.04` 以 `/home/liujinglu/anaconda3/bin/python -m pytest -q` 重跑现有测试，结果 `42 passed, 2 warnings in 31.82s`，退出码 0。两条警告来自 PyLk 的 Cython writhemap/linkingnumber 未编译，pytest 回退到 Numba；本轮没有修改测试文件，因此该结果只作当前工作树回归基线。WSL 默认沙箱调用返回 `WSL_ACCESSDENIED`；用户已授权的只读环境检查和测试运行经受控提权执行成功。`bash -lc` 未加载 `conda` 命令，随后使用已核实的 Conda base Python 绝对路径。
- 测试范围决定：长期目标要求补齐自动化软件验证，但本项目 `AGENTS.md` 当前登记明确写着不修改测试文件。尝试更新登记以纳入 `tests/test_chemistry_registry.py` 时，自动审查以“持续目标不等于对这一具体权限变更的明确授权”为由拒绝，并要求不得绕过。没有继续修改登记、测试或生产代码；需要用户明确授权修改测试文件后，才能按 TDD 实现化学合同。
- 2026-10-27 路径源码静态审计：`SplineFrames` 默认以 0.34 nm 采样并按 10.5 bp/turn 扭转；`StructureGenerator` 假设两条反平行互补链，帧与配对数通过 `zip` 对应，尚无数量相等的前置校验。`Extender` 线性延长既有双链帧，长度硬编码为 0.34 nm，`shape` 只存储而未参与路径生成。`Connector` 使用 DNA 默认参数；默认分支的 `distance` 对两端 4×3 帧矩阵求 Frobenius 范数，混合了以 nm 表示的原点与无量纲轴，不能作为物理距离。以上来自静态源码检查，没有修改或运行这些路径；设计、计划和交接文件已记录相应风险及改造顺序。
- 本轮交付检查：`DESIGN.md`、`PLAN.md`、`PROGRESS.md`、`HANDOFF.md` 的 STC 文档检查均为 0 error，warning 数分别为 33、20、31、21；`git diff --check` 通过。Git 仍提示 `mdna/modify.py` 下次触碰时可能发生 LF→CRLF 转换。生产代码和测试文件未改动。
- 2026-10-27 CCD 组件复核：用 WSL `dip2` 中 Gemmi 0.7.5 运行 `scripts/rna_pilot/audit_ccd_components.py` 并将 JSON 打印到终端，未覆盖工作区产物。A/C/G/U 四条原始记录均为 `RNA LINKING`；组件 ID、`O2'`、理想坐标完整性、有限坐标、键端点解析均通过；原子/键计数分别为 A 37/39、C 35/36、G 38/40、U 34/35，输出 SHA-256 与 manifest 相同。这只核实化学组分记录，不证明聚合物模板、RNA 构象或路径生成正确。
- 连接态合同细化：对照 `artifacts/rna_pilot/reference/4U3R.audit.json` 与 CCD 审计，记录 4U3R 观测到的 5′-OH、内部 `O3'–P`、3′-OH 状态。`DESIGN.md` 现在要求保留 CCD 原始定义，再按端基和连接状态派生残基图；明确记录离去原子、形式电荷、氢原子与几何来源。该数据模型仍未编码。
- 缺口闭合基准设计：`DESIGN.md` 增加完整结构派生盲测协议，要求真值坐标与构建输入隔离，按 PDB 条目/结构家族划分模板库和盲测集，禁止使用缺口自身坐标拟合后报告 RMSD，并分别记录锚点、端口、局部几何和环境冲突。明确 4U3R 只覆盖短 dsRNA 双螺旋；天然 RNA 环区需要独立参考集。本轮只定协议，未构造盲测集或运行求解器。
- 2026-10-27 DNA 盲测数据候选审计：只读解析本地 `docs/notebooks/pdbs/1kx5.pdb`。文件头标注 1.9 Å 核小体核心颗粒、147 bp DNA；Gemmi 报告分辨率 1.94 Å。链 I/J 各 147 个 `DA/DC/DG/DT` 残基，残基编号 -73 至 73；序列反向配对比较 0 个不匹配，未发现 alternate conformer。按标准核苷酸重原子名集合检查时，仅两条链首端 DA 缺 `P/OP1/OP2`；各链 146 个 `O3'–P` 距离范围分别为 1.5811–1.6169 Å 和 1.5734–1.6155 Å。反向索引 `C1'–C1'` 距离 9.996–11.357 Å，均值 10.644 Å，暂作配对注册初筛。文件 SHA-256 为 `F950CC46449654C6B3352D5AAC6338D85DB02E4C38049C6FD414CAE2D5C4A450`。该条目可作蛋白结合弯曲 DNA 的候选，不代表自由溶液 DNA；标准配对工具复核、盲化文件、输入/真值隔离和运行清单未完成，因此尚未准入盲测集。未改生产代码或测试。
- 2026-10-27 几何工具能力核查：使用用户已授权的 WSL `Ubuntu-22.04`，分别查询 `dip2` 和 Conda `base` 的 `PATH`。`x3dna-dssr`、`find_pair`、`analyze`、`phenix` 均未注册为可执行命令；未安装工具，也未修改环境。1KX5 碱基配对和标准 helical 参数仍需通过现存 Coot/Phenix 接口或后续批准的独立工具完成交叉核验。
- 2026-10-27 本轮文档检查：STC `for-document` 检查 `DESIGN.md`、`HANDOFF.md`、`PROGRESS.md` 均为 0 error，分别报告 35、22、31 条 warning；机器诊断未作为科学验收。`git diff --check` 通过。未运行项目测试，本轮未改代码。
- 2026-10-30 缺口候选续核：按 A–T 和 G–C 供体/受体原子对计算 1KX5 双链的 354 个重原子距离，341 个不超过 3.5 Å，11 对至少一个距离高于该筛查阈值。候选窗口为链 I 作者编号 -1、0、+1（`AAT`）及链 J +1、0、-1（反向配对为互补序列）；6 个接触距离为 2.788–3.085 Å。该计算是距离筛查，不是标准碱基配对分类。只读行筛选得到拟生成遮蔽输入 123 个原子记录；输入/真值的字节哈希已计算，但文件未写出，且脚本实现未获执行。RCSB 页面确认 1.94 Å、两条 147 nt DNA 链及标签链 A/B 与本地作者链 I/J 的对应。官方条目见 https://rcsb.org/structure/1KX5 。
- 2026-10-30 文档写入恢复：仅更新项目已登记的 `DESIGN.md`、`HANDOFF.md`、`PROGRESS.md`，补入上述 1KX5 局部配对距离和限制；未创建缺口生成脚本或盲测文件。此前脚本补丁曾因自动审查使用额度限制未执行，本次不通过其他路径绕过。测试文件仍未授权，本轮不改测试或生产代码。
- 2026-10-30 文档验证：STC `for-document` 检查 `DESIGN.md`、`HANDOFF.md`、`PROGRESS.md` 均为 0 error，warning 数为 36、22、33；`git diff --check` 通过。项目工作树仍有此前未提交代码与数据变更；本轮只增加文档证据，未运行项目测试。
- 默认 Python 3.13.2 可用 NumPy/SciPy/Gemmi，但缺 MDTraj、Biopython、OpenMM、h5py、PDBFixer。Phenix Python 可导入 `mmtbx`、`h5py`、Gemmi，已用于 HDF5 读取。WinCoot 默认环境此前未找到数据字典；按照 `wincoot.bat` 配置 `COOT_PREFIX`、`COOT_DATA_DIR` 等变量后，标准 A/C/G/U 与 DA/DC/DG/DT 组件数据加载成功，`ideal_nucleic_acid` 可运行。
- MDTraj 可用环境：在用户本机 WSL `Ubuntu-22.04`（发行版内部系统为 Ubuntu 26.04.1）发现 `/home/liujinglu/anaconda3/envs/dip2/bin/python`，Python 3.10.18、MDTraj 1.10.3、NumPy 2.2.6、SciPy 1.15.3、Gemmi 0.7.5、OpenMM 8.3.1、h5py 3.14.0。OpenMM 列出 Reference、CPU、CUDA 平台；未创建模拟 Context、未核实 CUDA 设备可执行性，也未运行 MD。无依赖安装或远程作业。
- 生成 RNA 原型：`scripts/rna_pilot/run_with_wincoot.ps1 --sequence UCGUACGA`。Coot 输出 2 条链、16 残基、340 原子；Gemmi 独立读取到两条 `UCGUACGA` 链，所有残基有 `O2'`。14 个链内 `O3'–P` 距离约 1.6039–1.6050 Å。文件及参数哈希见 `artifacts/rna_pilot/ideal_A_dsRNA_UCGUACGA.manifest.json`。
- 原型为理想化 A-form 模型；与 4U3R 链 A 经 93 个共同糖/骨架重原子叠合后，全 167 个共同重原子的 RMSD 为 1.688 Å。此值仅描述坐标差异，未比较密度或独立力场；模型不是 MDNA 内部生成结果。复现脚本已把后续 Coot 自动备份目录重定向到项目内，首次生成时产生的外部备份仍保留在原位置。
- 本轮新增 `mdna/chemistry.py`，修改 `mdna/generators.py`、`mdna/modify.py`、`mdna/nucleic.py` 和 `mdna/utils.py`：统一当前模板映射、按组件身份命名残基、复制模板键图、按链拓扑映射互补残基。随后在 WSL 逐一用 4-bp 输入构建 13 个注册代码，所有残基名与模板键图匹配，索引连续且坐标有限。一次 B:S 互补突变中两种模板的内部键分别为 24/24 和 21/21，6 条链内 `O3'–P` 键保留，拓扑原子索引连续。此次针对性运行核查不是项目测试套件，也不构成结构科学验收。
- 突变核验先暴露旧实现的问题：第二次突变前索引不连续，留下 7 条旧碱基键。现改为从原始轨迹一次重建拓扑，并对每帧映射模板坐标；同一 B:S 核验后无缺键或多余键。单碱基输入的样条初始化曾报 `ValueError: Invalid inputs`；因此 13 代码核验使用 4-bp 输入。单/短序列边界仍需评估。
- NVIDIA RTX 4060 8 GB 可见；诊断时显存占用约 2.3 GB、GPU 利用率约 33%。此处未识别占用进程。当前阶段不需要 GPU 或远程计算。

## 未完成与限制

- 多数 HDF5 模板原始结构来源和糖环构象依据未知；PDB/HDF5 文件相互一致不代表其来源已追溯。
- 六个同序列 RNA 条目的坐标和 wwPDB 报告已初审，官方 map coefficients 可由 Gemmi 重建；尚未将 MDNA 候选结构放入这些地图计算密度拟合指标，也未完成参考组之间的 RNA 几何差异分析。
- `DESIGN.md` 记录当前设计和分阶段方案。RNA CCD 单体、连接、端基状态和序列拓扑已通过专项软件测试；RNA 聚合物构象坐标、显式公开 API、路径放置、mmCIF 输出映射和 gap solver 尚未实现。
- `mdna.make()` 尚无 `chemistry` 参数；RNA 序列图保留组件局部 CCD 坐标，尚未完成三维位置和键几何拼接；DNA–RNA 混合链也未接入。
- 未生成 MDNA 内部 RNA 结构；Coot 原型不是实验结构拟合。未执行几何优化、MD、地图拟合、OneDep 操作或远程计算。
- 远程 191/167 先前探测到的系统 Python 未发现 MDTraj；WSL `dip2` 适用于结构核查但没有 pytest，WSL `base` 可运行现有测试。结构构建和突变路径有针对性运行证据；Coot 与 4U3R 的坐标差异已计算，但新功能仍没有正式测试覆盖，也没有密度拟合或结构科学验收。
- 本地代码克隆和文档记录只是软件工作区基线，不是结构科学验收。

## 下一步

下一步：先核查 1BNA 的结构家族归属、配对注册和缺口环境，再用 1KX5 模板和遮蔽的 1BNA 真值建立 DNA 单残基锚定缺口评估；检查序列覆盖不足与无解报告。之后扩展独立来源 RNA/DNA suite 覆盖，完成 DNA 双锚闭合和 RNA 元素特异环境/局部几何筛选，并加入互补双股路径输入。跨来源片段若不能在显式限值内保持共享坐标与来源键长，必须拒绝或另建受约束内部坐标求解器；不能用平均坐标掩盖不相容。当前结果不能推广到未覆盖序列、天然 RNA 环区或任意核酸。MD 模拟不是结构构建的阻塞项。

## 2026-10-30 续做：RNA 聚合物拓扑编译

- 新增 `compile_polymer_graph()` 与不可变 `PolymerGraph`，依据有序组件 ID 和逐位 3′→5′链接 ID 汇总组分内键；应用连接定义中的上游/下游离去原子，并添加跨残基端口键。组件顺序或连接数量不匹配时明确失败。
- 新增 5 个测试覆盖成功编译、错误方向、连接数不匹配、全部 16 种相邻 RNA 组分组合，以及原子元素/电荷/坐标保留。原子数据合同用例先因 PolymerGraph 只存名称而失败；改为 `PolymerAtom` 保留 `AtomDefinition` 后通过。化学注册表文件合计 16 passed、2 warnings。
- WSL 执行环境：`Ubuntu-22.04` Conda `base` `/home/liujinglu/anaconda3/bin/python`；`dip2` 无 pytest。WSL 默认调用一次返回 `WSL_ACCESSDENIED`，随后在用户已授权的 WSL 范围内运行成功；没有安装依赖。
- 完整回归：`/home/liujinglu/anaconda3/bin/python -m pytest -q` 运行结束，`58 passed, 2 warnings in 31.38s`，退出码 0。专项测试为 `16 passed, 2 warnings in 5.92s`。两条警告来自 PyLk 的 Cython writhemap/linkingnumber 未编译，测试回退到 Numba。
- 打包检查：`pyproject.toml` 已声明 wheel 强制包含 `mdna/data/rna_components.json`，WSL Python `tomllib` 解析结果正确。当前 Conda `base` 有 `build`、没有 `hatchling`；未安装依赖，因此没有生成或检查 wheel。
- RNA 端基化学状态、坐标模板、路径 API、独立几何/密度核验和缺口闭合均未完成。该测试结果只证明现有软件测试范围内行为通过。

## 2026-11-03 续跑检查点：goal 工具限额与端基转换入口

- Goal 面板实查状态为 `usageLimited`；累计 `tokensUsed=984991`、`timeUsedSeconds=4230`，`remainingTokens=null`。这是 goal 执行额度状态，不是软件测试失败、项目依赖阻塞或用户撤销目标。当前工具没有恢复/扩额 goal 的操作；后续可按本文件与 `PLAN.md` 在普通任务轮次继续，goal 面板状态需由宿主额度机制恢复或创建新目标后再追踪。
- 阅读本地 `artifacts/rna_pilot/reference/4U3R.audit.json`：链首 5′-OH 残基有 `HO5'` 且无 `P/OP3/HOP3`；链尾有 `P` 和 `HO3'`，无 `OP3/HOP3`；内部残基有 `P`，无 `OP3/HOP3/HO3'/HO5'`。这是 2026-10-27 的本地审计产物，本轮读取但未重跑 mmCIF 审计。
- 下一项应新增端基状态数据合同和测试：区分 5′-OH、内部、3′-OH；以连接图声明删除/添加的原子与键；HO5′ 几何必须标记来源或保持待生成，不能复制 CCD 单体坐标冒充已验证位置。之后才把状态图接入带坐标 RNA 构建。

## 2026-11-03 续做：RNA 端基派生与序列拓扑编译

- 新增 `ComponentState` 和 `derive_rna_component_state()`。按显式 5′/3′状态派生 A/C/G/U 组件图，支持 5′-OH、5′-单磷酸、内部磷酸二酯连接、3′-OH；转换记录 CCD 组件哈希及 `4U3R.audit.json` 证据哈希。
- 5′-OH 派生删除磷酸基团、保留 `O5'` 并增加 `HO5'`—`O5'` 键。`HO5'` 坐标保持为空，状态标记为 `incomplete`；未从 CCD 单磷酸理想坐标伪造末端氢坐标。内部状态删除 `OP3/HOP3/HOP2/HO3'`，3′-OH 状态保留 `HO3'` 并删除 `OP3/HOP3/HOP2`。
- 新增 `compile_rna_polymer_sequence()`：对标准 A/C/G/U 序列自动指定首位、内部和末位状态，编译组分内键和 3′→5′跨残基键，保留每个残基的化学状态及链接 ID。该函数输出拓扑图和单体局部 CCD 坐标，不做三维放置；未知碱基在构图前拒绝。
- 测试先行：四项端基派生测试和三项序列编译测试最初因接口缺失而失败；实现后通过。另覆盖四个标准碱基的内部、链端及单磷酸状态组合。
- WSL `Ubuntu-22.04` Conda `base` 专项测试：`24 passed, 2 warnings in 6.77s`。完整测试：`66 passed, 2 warnings in 35.35s`，退出码 0。两条警告仍为 PyLk Cython 实现未编译并回退 Numba。
- Goal 面板重新核查仍返回 `usageLimited`，数据未随时间自动重置；本轮继续按项目状态文件推进，面板 goal 本身仍不能由当前工具扩额或恢复。
- 当前限制：RNA 端基图与聚合物键图有软件测试；新增 `HO5'` 坐标缺失，尚未生成 MDNA RNA 原子坐标、未比较 RNA 局部几何/密度，未实现路径 API 或双锚缺口求解器。

## 2026-11-03 续做：刚体路径帧输入合同

- 在 `StructureGenerator` 内、序列模板加载前校验目标帧：形状必须为 `(n_bp, 4, 3)`、帧数非零、坐标有限；给定序列时帧数必须与其长度一致。此前逐碱基对放置通过 `zip()` 配对，长度不一致会静默截断；现在明确拒绝。
- 校验 3 个基向量构成正交归一右手坐标系（Gram 矩阵单位误差容限 `1e-3`，行列式须为正），避免刚体放置把缩放或镜像混入原子坐标。
- TDD 证据：新加的四类输入用例先失败（长度不匹配未拒绝、形状错误走到线代广播异常、非有限帧未拒绝）；实现后通过。另两项正交/手性用例先失败，实现后专项 `tests/test_generator_contract.py` 为 6 passed、2 条既有 PyLk 警告。
- 完整回归：WSL `Ubuntu-22.04`，`/home/liujinglu/anaconda3/bin/python -m pytest -q`，`72 passed, 2 warnings in 47.16s`，退出码 0。两条警告为既有 PyLk Cython 实现未编译并回退 Numba。本记录只覆盖软件输入合同，不证明目标路径上 RNA 原子几何或科学适用性。
- 只读兼容探查：WSL `dip2` 的 MDTraj 读取 `artifacts/rna_pilot/ideal_A_dsRNA_UCGUACGA.pdb` 得到 2 条链、16 个残基；`NucleicFrames` 提取到 8 个碱基对帧，数组形状 `(8, 1, 4, 3)`，数值有限。此结果表明现有碱基参考帧算法能读取该理想 RNA 原型；不构成配对分类、标准 helical 参数核验或 RNA 生成能力验收。
- 未运行 MD、未安装依赖、未向远程节点提交任务。下一步应设计完整核酸姿态/片段构象到路径的转换；中心线仍不足以确定绕切线的扭转相位。

## 2026-11-03 续做：双链帧输入边界与 RNA 分析基线

- `NucleicFrames` 先前未检查两条选中链的索引数量、有效范围、是否重复、是否为空或残基数是否相等。链数不匹配会晚至索引或参考帧分析时报错；长度不等可能无法定义逐位碱基对。现在在几何计算前检查这些条件并给出明确 `ValueError`。
- `tests/test_geometry_contract.py` 新增链索引、空链、链长不等和 RNA 实例回归共 7 项。前六项先失败，暴露 `IndexError`、碱基识别失败或缺少目标校验；RNA 参考帧提取回归最初通过。实现后专项测试为 7 passed；完整 WSL 回归为 `79 passed, 2 warnings in 31.67s`，退出码 0。
- WSL `dip2` 读取理想 Coot dsRNA PDB 与 4U3R mmCIF，`NucleicFrames(fit_reference=False/True)` 均返回 8×1×4×3 有限帧。局部 MDNA 参数均值分别为：Coot 3.268/3.237 Å rise、31.994/31.964° twist；4U3R 3.131/3.118 Å、33.060/33.172°。`fit_reference` 分别表示 False/True。
- 本轮查明旧比较混淆了局部 step `Rise/Twist` 与局部 helical `Helical rise/Helical twist`。官方 3DNA 手册定义局部 helical 轴为 `cross(x2 - x1, y2 - y1)`；`NucleicFrames` 原有输出属于 step 参数，不能直接拿去比较 helical 表格。
- 新增 `calculate_local_helical_parameters()` 和 `NucleicFrames.helical_params`，单独返回 helical rise（Å）与 twist（°），不改变旧 `step_params`。对六个实验条目计算所得均值与 Schaffer et al. 表 1 的差值范围为 rise `-0.005..+0.018 Å`、twist `-0.179..+0.175°`；算法与来源见本文件、函数文档及 `x3dna_published_parameters.json`。
- 增补单碱基对边界：一个 base pair 没有相邻步，`NucleicFrames` 现在返回形状 `(n_frames, 0, 2)` 的空 helical 数组，同时保留该碱基对帧。
- `tests/test_geometry_contract.py` 增至 11 项，覆盖六条目均值、退化局部轴、非有限坐标、链选择边界和单碱基对边界。WSL `Ubuntu-22.04` 完整回归为 `83 passed, 2 warnings in 33.78s`，退出码 0；两条警告是 PyLk Cython 未编译并回退到 Numba。
- 来源：Lu et al., 3DNA v1.5 manual, §5.6；Schaffer et al., 2016, Table 1，DOI `10.3390/ijms17070988`。该交叉核验验证六个已归档模型上的均值，不证明任意 RNA 序列、非典型配对或 RNA 路径构建正确。

## 2026-11-03 续做：RNA CCD 单体与聚合物坐标适配性审计

- 新增 `scripts/rna_pilot/evaluate_ccd_to_polymer_fit.py`，用 proper-rotation Kabsch 算法把 CCD 理想碱基环拟合到六个实验参考的每个 RNA 残基。脚本输出逐残基重原子偏差、相邻连接距离和输入文件哈希；结果保存到 `artifacts/rna_pilot/reference/ccd_to_polymer_fit.json`。
- 审计覆盖 6 个条目、96 个残基、84 个链内相邻连接。碱基环拟合 RMSD 均值 `0.0468 Å`；拟合后全重原子、糖、骨架 RMSD 均值分别为 `3.240 Å`、`2.854 Å`、`5.147 Å`。单体独立拟合推算的 `O3'–P` 距离均值为 `7.142 Å`，而参考坐标均值为 `1.606 Å`。差异说明 CCD 单体的各自理想坐标不能只靠将碱基环拟合至目标坐标系后独立放置来复现聚合物构象。
- 该审计未调整糖环、糖苷键或磷酸二酯扭转，不检验内坐标建模；因此不能据此排除“CCD 化学图 + 聚合物构象库/约束闭合”的方法。方法依据包括 RNA backbone rotamer/suite 文献、Mak 单核苷酸闭合和离散 RNA 库研究；来源及适用边界已写入 `DESIGN.md`。
- 新增 Kabsch 刚体拟合测试 3 项：已知旋转/平移恢复、非有限输入拒绝、共线点导致的方向歧义拒绝。Conda `base` 专项结果为 `3 passed`。`dip2` 环境执行结构审计成功；该环境没有 pytest，base 环境没有 Gemmi，因此分别使用各自现有能力，未安装软件。
- 全量 WSL 回归：Conda `base` 执行 `/home/liujinglu/anaconda3/bin/python -m pytest -q`，结果 `86 passed, 2 warnings in 33.39s`，退出码 0。两条警告是现有 PyLk Cython 扩展未编译后回退到 Numba。
- 本目标已在下一节完成 suite 覆盖与几何变异编目。下一步实现按序列、目标帧和端点残差筛选的片段放置原型。当前六个结构均为同一 8-mer，不能支撑任意序列或天然 RNA 环区的构象广度声明。

## 2026-11-03 续做：提取来源可追溯的 RNA suite 片段库

- 新增 `scripts/rna_pilot/extract_rna_suite_library.py`，只提取链内两端均处于内部磷酸二酯态的双核苷酸片段。每个片段含实验重原子坐标、CCD 内部态原子键、上游 `O3'`—下游 `P` 键、下游相对上游的帧变换、源残基标识及坐标/化学定义 SHA-256。
- 首次用任意碱基环质心帧统计跨链片段时发现同类型样本出现约 9 Å 的离群 pairwise RMSD。检查相对帧后确认该内部坐标系存在方向符号歧义。已改用 `mdna.geometry.ReferenceBase` 同源的 Tsukuba 锚点和右手系，复算后最大 suite RMSD 降至 1.176 Å。前一版帧定义未作为建模证据保留。
- WSL `dip2` 从 6 个参考条目提取 60 个 suite，覆盖 AC（12）、CG（24）、GU（12）、UA（12）4 种二核苷酸；A/C/G/U 共 16 种组合中 12 种未观测。60 个片段的 `O3'–P` 距离为 1.5979–1.6146 Å，均值 1.6062 Å。结果及逐条来源见 `artifacts/rna_pilot/reference/rna_suite_library.json`。
- 相同输入第二次运行后，输出 JSON 的 SHA-256 仍为 `6F50E834817A2025BAEF53CD98E6E7575D29294F851A2CD799313658D90296A9`。该检查证明当前脚本输出可重复，不证明片段选择或后续构建有科学效度。
- 同序列 suite 直接在 Tsukuba 上游帧中的全重原子 pairwise RMSD 中位数为 0.351–0.468 Å；最大值为 0.619–1.176 Å。该分布只描述这 6 个同序列晶体结构，不能解释成热力学权重或一般 RNA 构象总体。
- 库内自检验证唯一原子键、有限坐标、键端点存在、`O3'`/`P` 端口存在、相对旋转正交且为右手。Kabsch、Tsukuba 帧、片段校验和构象差异汇总的专项测试为 7 passed。WSL Conda `base` 全量测试为 `90 passed, 2 warnings in 34.50s`，退出码 0。
- 当前产物是有来源的片段数据，不是序列级 RNA 构建器。缺少 12 种二核苷酸、末端片段、未配对区域和多种骨架状态。下一步为覆盖检查、片段候选对路径帧的刚体映射、共享残基连续性残差和留一结构验证；覆盖不足必须明确拒绝，不能替换成另一碱基序列的片段。

## 2026-11-03 续做：RNA 单 suite 刚体放置原语

- 新增 `mdna/rna_fragments.py`：`RNAFragmentLibrary.from_json()` 校验 suite 数据结构和来源哈希字段；`get_suites()` 只接受标准 A/C/G/U 二核苷酸，并对有效但未覆盖的组合抛出 `UnsupportedSuiteSequenceError`，错误信息列出当前覆盖组合。
- `place_suite()` 将一个实验 suite 映射到调用方给定的上游 Tsukuba 帧，输出 Å 坐标、保留原子/键记录及预测下游帧。上游帧可用 Å 或 nm，输出统一为 Å；可选目标下游帧按 Å 输入，返回平移残差（Å）和旋转残差（度）。输入帧必须有限、正交归一且右手；suite 必须含上游 `O3'`/下游 `P`，局部坐标和相对旋转需通过有限性与刚体检查。
- 该模块只放置单个双核苷酸片段，不选最佳构象、不生成连续序列、不调整片段内部坐标、不做边界拼接或双锚闭合。未覆盖二核苷酸会拒绝；不能把 4/16 组合及同序列的 6 个来源结构解释为通用 RNA 构象覆盖。
- WSL `Ubuntu-22.04` Conda `base` 专项测试：`tests/test_rna_fragment_placement.py` 与 `tests/test_rna_fragment_audit.py` 共 `14 passed, 2 warnings`。全量测试 `97 passed, 2 warnings in 34.82s`，退出码 0。两条警告仍为 PyLk Cython writhemap/linkingnumber 未编译并回退 Numba。`git diff --check` 通过；只报告既有 `mdna/modify.py` LF→CRLF 提醒。
- 未运行 MD、未安装依赖、未提交远程任务。下一步是带有共享残基连续性指标的多 suite 有界路径候选拼接，并用留一来源结构检验；路径候选工作完成前，不能声称标准 dsRNA 路径构建已实现。

## 2026-11-03 续做：有界 RNA 多 suite 路径候选

- 新增 `RNAFragmentLibrary.select_suite_path()` 与 `RNAFragmentPathSelection`。输入标准 A/C/G/U 序列、逐残基 `(n,4,3)` 刚体帧、单位，以及调用方指定的下游平移/旋转和共享残基重原子 RMSD 上限。逐位检查二核苷酸库覆盖，按每个目标帧筛选 suite，再用动态规划在相邻片段间按共享残基重原子 RMSD 约束和归一化残差分数选出最低分路径；同分按 suite ID 稳定排序。没有符合条件的局部帧或共享残基组合会报 `NoCompatibleRNAFragmentPathError`。
- 新增测试覆盖路径按共享残基挑选构象、目标下游帧超限拒绝、共享残基断裂拒绝，以及真实 suite 数据中覆盖序列 `ACGUA` 的候选可复现选择。对真实库的路径帧由库中 suite 相对变换生成，因此这是数据/算法自洽检查，不是独立结构验证或对盲测真值的泛化评估。
- WSL `Ubuntu-22.04` Conda `base` 全量回归 `102 passed, 2 warnings in 34.54s`，退出码 0。两条警告为 PyLk Cython 扩展未编译并回退到 Numba。没有运行 MD、安装依赖或提交远程作业。
- 该 API 输出分开的片段坐标与残差，不合并共享残基原子，也不改动内坐标；没有检查整链键角、糖环、碰撞或终端锚点闭合。因此 `select_suite_path()` 只完成候选序列选择，不是已完成的 RNA 结构构建器。下一步制定拼接规则并对整链几何做独立验证。

## 2026-11-03 续做：带几何漂移限值的 suite 坐标装配

- 新增 `RNAFragmentAssembly` 和 `RNAFragmentLibrary.assemble_suite_path()`。装配前核对每个放置片段仍与注册 suite 的序列、原子清单和键图一致；逐共享残基核对原子清单/元素和各共享原子坐标；调用方必须提供最大共享原子位移和最大键长变化限值。超限即拒绝，不做坐标平均。成功时按链序号/原子名确定性去重并合并键图，返回来源 suite IDs、接口 RMSD、最大原子位移及最大键长变化；结果标记开放 5′ `P`（residue 0）与 3′ `O3'`（末位残基）延续端口。
- 键长诊断只衡量装配相对来源 suite 坐标的变化，不判定所有共价键是否达到实验或力场目标值。
- WSL 专项测试覆盖成功装配、共享原子越限拒绝、错误端基态拒绝和 4U3L chain A 三个连续内部 suite。该 4 残基 CGUA 片段两端保持开放的内部磷酸二酯延续端口；装配后共享原子位移及来源键长变化均 `≤1e-4 Å`；3 条 `O3'–P` 为 `1.55–1.65 Å`。这是来源内几何复现，不是来源独立的盲测。
- WSL `Ubuntu-22.04` Conda `base` 全量测试为 `106 passed, 2 warnings in 34.00s`，退出码 0。警告仍为 PyLk 的 Cython writhemap/linkingnumber 未编译并回退 Numba。未安装依赖、未运行 MD、未提交远程任务。
- 限制：suite 库不覆盖 5′/3′端片段；RNA `HO5'` 仍无坐标；坐标/键记录尚未接入公开输出/`mdna.make()`；跨来源可组合性、双链配对、整链键角/糖环/碰撞、密度支持和锚定缺口闭合未验证。下一步接入 RNA 拓扑/输出，并补齐末端模型与留一来源验证。

## 2026-11-03 续做：内部 RNA 片段导出与键图往返

- `RNAFragmentAssembly.to_mdtraj()` 把已装配的内部 RNA 重原子坐标从 Å 转为 MDTraj 使用的 nm，按序列建立 A/C/G/U 残基，并建立片段中的共价连接拓扑。导出前检查开放的 5′ `P`/3′ `O3'` 端口、残基编号、重复原子、元素、有限坐标及每个残基的 `C1'`/`O2'`。
- `RNAFragmentAssembly.save_pdb()` 写出单帧 PDB，并加入显式 `CONECT` 记录。排查发现 MDTraj 默认 PDB 输出不含 `CONECT`，重载时会根据核苷酸模板推断残基内键，却漏掉跨残基 `O3'–P` 键。新增连接记录后，MDTraj 重载可恢复原装配键数。
- 使用 4U3L chain A 连续三个内部 suite（CGUA）验证导出：85 个原子、4 个残基、94 条拓扑键；PDB 重载后原子数、残基数和连接边集合相同，坐标差不超过 0.0011 Å。`O3'–P` 仍为 1.55–1.65 Å。专项测试 `tests/test_rna_fragment_placement.py` 为 17 passed；与 RNA 片段审计测试合计 24 passed。完整 WSL `Ubuntu-22.04` Conda `base` 回归为 107 passed、2 条 PyLk Cython 未编译并回退 Numba 的警告，退出码 0。
- 该结果证明当前内部片段到 MDTraj/PDB 的软件往返行为，不证明端基完整性、跨来源组合、全链几何或实验结构一致性。导出保持开放 5′ `P` 和 3′ `O3'` 延续端口；没有补 `HO5'`，也没有接入 `mdna.make()`。
- 下一步：从有来源的实验 RNA 聚合物残基获取末端坐标态，定义端部 suite/端基闭合规则；随后把序列化学图与片段坐标统一成完整单链对象，再设计双链建模接口。未知覆盖和不相容构象仍须明确拒绝。

## 2026-11-03 续做：实验 RNA 端基局部几何审计

- 新增 `scripts/rna_pilot/audit_terminal_geometry.py`，只读解析已归档的 6 个同序列实验 mmCIF。每条链分别把 5′/3′ 末端核苷酸与同链最近的同碱基内部核苷酸比较，不做坐标拟合或修改。
- 6 个条目提供 12 个 5′ U 和 12 个 3′ A 比较。`C5'–O5'` 键长差绝对值中位数为 0.00258 Å、最大值为 0.00837 Å；`C4'–C5'–O5'` 键角差中位数为 0.310°、最大值为 0.926°。`C3'–O3'` 键长差绝对值中位数为 0.00181 Å、最大值为 0.00850 Å；`C4'–C3'–O3'` 键角差中位数为 0.228°、最大值为 0.782°。
- 结果写入 `artifacts/rna_pilot/reference/terminal_geometry_audit.json`。相同 WSL `dip2` 命令连续运行两次，SHA-256 均为 `3D8FA70531DB80240F2DAEF77130D833CF1262AE8848BDFCF9617013482ED873`。该审计说明这些局部键长/键角在本组结构中相近；未比较末端氢位置、端基坐标迁移、整链扭转或新建链的跨端口几何，不能据此把内部残基坐标直接声明为端基构象。
- 当前观察组的 5′ 末端序列上下文为 U-C，3′ 末端为 G-A。下一步从实验 mmCIF 中提取两类带端基化学态的边界 dinucleotide suite。放置时检查共享残基 RMSD、跨片段 `O3'–P` 距离与端基局部几何；暂时只支持数据覆盖的边界序列，其他端点明确拒绝。

## 2026-11-03 续做：RNA 端部 suite 提取与按条目留一迁移评估

- 将 `extract_rna_suite_library.py` 的化学图派生改为接受显式 5′/3′状态；内部 suite 默认状态保持不变。新增 `extract_rna_terminal_suites.py`，从六个归档 mmCIF 的两条链提取首两个和末两个核苷酸，并按对应端基状态对照 CCD 派生重原子清单与键图。提取器拒绝不支持的端部角色或原子组成不匹配的来源样本。
- 端部库共 24 条：5′ `UC` 12 条、3′ `GA` 12 条。24 条 O3′–P 距离范围为 1.5946–1.6125 Å，均值为 1.6056 Å。每条记录含原始结构哈希、化学态、键图、相对上游 Tsukuba 帧的坐标和残基来源。端部库 SHA-256 为 `8BF948C69E11ADBDFD60F88E8D1843CF9F872610FA8832E06BA3DB587C6D4FC9`。
- 新增端部状态单元测试，检查 5′-OH/3′-OH 的残基状态、P 原子清单和错误端部角色拒绝。`tests/test_rna_terminal_suites.py` 与 `tests/test_rna_fragment_audit.py` 在 WSL Conda `base` 合计 10 passed、2 条 PyLk 回退警告。端部提取与评估脚本在 WSL `dip2` 运行成功。内部 suite 库重建后的 SHA-256 仍为 `6F50E834817A2025BAEF53CD98E6E7575D29294F851A2CD799313658D90296A9`，表明原内部库未变。
- 新增 `evaluate_rna_terminal_suite_loo.py`。按 PDB 条目留一，排除整个来源条目后，每个案例用其他条目同角色/同二核苷酸的 10 个候选；共 24 个案例、240 个候选。候选只放入留出链的上游帧，留出原子坐标用于评分；目标下游帧取自留出结构并作为姿态约束，因此结果属于同序列、oracle 下游姿态条件下的迁移评估。评估不按 RMSD 选候选，也没有使用预设阈值。
- 5′ 的下游帧平移残差中位数/P95/最大值为 0.451/0.710/0.826 Å，旋转残差为 5.369/9.565/11.433°；全重原子 RMSD 为 0.258/0.451/0.496 Å。3′ 对应值为平移 0.362/0.646/0.769 Å、旋转 3.438/6.881/9.285°、全重原子 RMSD 0.433/0.708/0.768 Å。全部 240 对共享原子元素一致。JSON SHA-256 为 `328A78DE0F1D3606789C6ED443032E02A28F86E86A63EC280239F3EE3F17F3BE`；连续重建端部库并重跑评估后两个产物哈希不变。
- 该评估没有把真值候选坐标用于排序，但目标下游帧本身取自真值结构；6 个条目也都是同一 8-mer 双链结构组。因此不能称为盲测、其他序列泛化或完整 RNA 端基接受。端部 suite 尚未接入 `RNAFragmentAssembly`；下一步统一端部/内部候选图合同，处理共享的两残基坐标并检查新建连接，之后构建端基齐全的单链对象。
- 完整 WSL `Ubuntu-22.04` Conda `base` 回归为 110 passed、2 条 PyLk Cython 未编译并回退 Numba 的警告，退出码 0。文档和端基评估产物写入后，本轮未重新运行全套测试；源码末次全套运行即此结果。

## 2026-11-03 续做：端部 suite 接入路径候选与单链装配

- `RNAFragmentLibrary` 现可从 `from_json(internal_path, terminal_path=...)` 合并内部库和端部库。内部 suite 与 5′/3′ suite 按 `terminal_role` 和两个核苷酸的端基状态分别验证；5′-OH suite 要求首残基含 `O5'` 且不含磷酸组，3′-OH suite 要求末残基含 `O3'`。`get_suites(sequence, terminal_role=...)` 按所需化学态筛选，内部覆盖查询仍只报告内部 suite。
- `select_suite_path(..., include_terminal_suites=True)` 仅适用于至少 3 个残基的线性链：首步要求 5′-OH suite，末步要求 3′-OH suite，中间只接受内部态 suite。原有默认调用仍选择内部 suite。装配会拒绝位于链中段的端部 suite，并把端羟基记录为边界状态、无延续端口；开放端片段仍保留原有 P/O3′端口合同。MDTraj 输出只写观测重原子，不生成氢坐标。
- 新增测试覆盖端态筛选、内部/端部 JSON 来源清单与化学注册表一致性、显式端基原子清单、端部态 MDTraj 输出，以及 4U3L chain A 连续 `UCGUACGA` 的七段来源内回放。回放目标帧由同一批 suite 的相对变换生成；装配最大共享原子位移和来源键长变化均受 `1e-5 Å` 上限约束，输出为 8 残基对象。该回放证明端点与内部片段的软件组合行为，不是独立几何验证、跨来源泛化或盲测。
- 复核方法：WSL `Ubuntu-22.04` 中执行 `/home/liujinglu/anaconda3/bin/python -m pytest -q`，全套 `115 passed, 2 warnings in 34.10s`，退出码 0。两条警告为 PyLk Cython writhemap/linkingnumber 未编译并回退到 Numba。首次全量运行暴露两个测试夹具缺少端羟基所需的 `O5'`/`O3'`；补齐夹具后重跑全套通过。
- 未运行 MD、未安装依赖、未向服务器提交作业、未提交代码。下一步扩展带独立来源的 suite 序列覆盖，随后实现由给定逐核苷酸姿态或互补双股坐标驱动的公开 RNA 构建接口，并按来源隔离结构几何验证集；现有端部数据仍仅覆盖 5′ `UC` 和 3′ `GA`。

## 2026-11-03 续做：公开显式帧 RNA 单链构建 API

- 新增 `mdna.build_rna_chain_from_frames()` 并从 `mdna` 顶层导出。API 接收 `RNAFragmentLibrary`、标准 RNA 序列、`(n,4,3)` 目标基帧、坐标单位、三项路径兼容阈值、两项装配阈值，以及必填布尔值 `include_terminal_suites`。该函数依次筛选 suite 路径并执行来源图、共享坐标和键长变化检查；遇到覆盖缺失、路径不兼容或参数无效时明确抛错，不放宽阈值或替换 suite。
- 新增 `RNAChainBuildResult.to_report()`，记录算法标识、目标帧 SHA-256、输入单位、内部/端部库来源清单哈希、化学注册表哈希、suite ID、全部限值、帧残差、共享残基 RMSD、装配原子/键计数与端点状态。重复输入产生相同帧哈希；坐标变化后哈希变化。结果对象同时保留 `RNAFragmentAssembly`，可写 MDTraj/PDB。
- 4U3L chain A `UCGUACGA` 同源来源回放已改为通过包级 API 执行。7 个 dinucleotide suite 装配成 8 残基重原子对象；首末端记为 5′-OH/3′-OH，无开放端口，不生成氢。PDB 写出重载后原子、残基和连接数与 MDTraj 对象一致。帧与期望坐标由同一参考 suite 来源推导，所以这项检查仍是数据/软件往返，不是独立结构几何验证。
- 新增用户指南 `docs/guide/rna-path-building.md`，说明帧合同、必须显式填写的阈值、端基覆盖和失败行为；更新 `PROJECT_ENTRY.md`、`PLAN.md`、`DESIGN.md`、`HANDOFF.md` 与 RNA pilot README。指南示例中的阈值标为接口演示值，不是推荐或通用参数。
- WSL `Ubuntu-22.04` Conda base 专项回归：RNA suite 放置、审计、端基抽取共 `33 passed, 2 warnings`。完整回归：`/home/liujinglu/anaconda3/bin/python -m pytest -q` 得到 `116 passed, 2 warnings in 34.32s`，退出码 0。两条警告为 PyLk Cython 扩展未编译并回退 Numba。
- 本轮未构建 wheel，也未检查安装包在干净环境中的导入；WSL Conda base 没有 `hatchling`，且本轮未安装依赖。未运行 MD、未安装依赖、未提交远程作业或代码。下一步扩展具备独立结构来源的 suite 覆盖，再实现互补双股路径接口和来源隔离的结构验证。端部库仍限 5′ `UC`/3′ `GA`，内部库仍覆盖 4/16 种标准二核苷酸。

## 2026-11-03 续做：状态记录一致性与回归复核

- 更新 `mdna/rna_fragments.py` 的模块说明、`PROGRESS.md` 当前摘要、`HANDOFF.md` 的 API 状态和 `PROJECT_ENTRY.md` 的证据句，消除公开 API 已存在但文档仍称未实现的冲突。历史阶段记录保留原时间点状态。
- 通过用户已授权的 WSL `Ubuntu-22.04` Conda base 重跑全套回归：`116 passed, 2 warnings in 35.36s`，退出码 0。两条警告仍为 PyLk Cython 未编译并回退到 Numba。
- 对 `PROJECT_ENTRY.md`、`PLAN.md`、`PROGRESS.md`、`HANDOFF.md`、`DESIGN.md`、RNA pilot README 和 RNA 路径指南运行 STC `for-document` 检查，7 份文档均为 0 errors；warnings 仍存在，分别为 9、21、68、30、35、12、1 项。`git diff --check` 通过，只有既有 `mdna/modify.py` LF→CRLF 提示。
- 仍未构建 wheel：WSL Conda base 没有 `hatchling`，本轮未安装依赖。当前主阻塞转为独立来源 RNA suite 覆盖不足和双链/缺口几何算法尚未实现。下一步先设计可隔离来源的 suite 数据增补和 RNA 双链构建合同，再实现相应算法与结构验证。

## 2026-11-03 续做：标准 RNA 单残基双锚闭合原型

- 新增 `mdna.close_rna_gap_from_anchors()` 并从 `mdna` 包顶层导出。输入序列含两端锚残基和至少一个缺失位点，调用方提供两端右手基帧、锚残基重原子坐标、端点/共享残基/装配/锚位移硬限值、最大 suite 展开数和返回候选数。仅从标准 A/C/G/U 内部磷酸二酯态 suite 搜索，不将端部羟基 suite 用于内部缺口。
- 搜索按 suite ID 确定性深度优先枚举，按硬限值拒绝端点位置/方向残差、共享残基不连续、锚原子位移和装配键长变化不合格的路径。返回最多指定数量的已排序候选，并报告总可行数、拒绝计数、帧哈希、来源哈希和搜索状态。`search_budget_exhausted` 与穷尽无解分别报告。结果只证明已实现筛选范围内的软件/几何可行性，不检查周围环境碰撞、碱基配对、糖环质量或实验支持。
- 新增 `tests/test_rna_gap_closure.py`，覆盖精确闭合、多候选排序、锚点原子移动拒绝、回填端口键长拒绝、穷尽无解和预算耗尽。首轮全测运行发现三条既有 RNA builder 测试因函数返回代码被错误移动而失败；已修复函数体并重跑。RNA suite/端部/缺口专项为 `38 passed, 2 warnings`；最终全套 WSL Conda base 回归为 `121 passed, 2 warnings in 34.74s`，退出码 0。警告为 PyLk Cython 未编译并回退到 Numba。
- 新增 `scripts/rna_pilot/evaluate_rna_gap_closure_loo.py` 与 `artifacts/rna_pilot/gap_benchmarks/4u3r_A_CGU_single_residue.json`。脚本使用本地 4U3R chain A 的 C/G/U 两端锚点和 4U3R 以外的内部 suite。4U3R 全条目从候选库排除。求解器访问 220 个 suite 放置，穷尽后找到 33 个候选，报告排序前 25 个。最佳候选完整覆盖缺失 G 的 23 个重原子，RMSD 为 `0.1826 Å`；候选 assembly 内两条 `O3'–P` 为 `1.6066 Å`、`1.6133 Å`。按原始固定锚原子回填后，实际连接长度为 `1.6160 Å`、`1.5637 Å`，目标值为 `1.6067 Å`、`1.6079 Å`，相对来源 suite 键长的偏差为 `0.0094 Å` 和 `0.0442 Å`。固定两端锚原子最大偏移为 `0.2325 Å` 和 `0.3356 Å`。
- 该评估的候选来源仍是同一 8-mer 的离子条件结构组，不能证明独立结构家族泛化。只遮蔽一个 G；未做 DNA 闭合、多残基缺口、糖环/键角独立分析、环境碰撞、配对/堆叠、密度或 MD 评估。结构解析脚本在 WSL `dip2` 执行（Gemmi 0.7.5、MDTraj 1.10.3）；完整 pytest 在 WSL Conda base 执行。`dip2` 没有 pytest，base 没有 Gemmi；未安装依赖。
- 新增 `docs/guide/rna-gap-closure.md`；更新 `PROJECT_ENTRY.md`、`PLAN.md`、`DESIGN.md`、`HANDOFF.md` 和跨阶段规格。阶段 4/阶段 C 均记录为部分完成。未运行 MD、未访问网络、未提交远程计算、未安装依赖或提交代码。下一步优先加入候选环境非键冲突筛选和独立结构家族测试，再评估多残基搜索扩展与 DNA 闭合。

## 2026-11-03 续做：缺口候选环境重原子距离粗筛

- 扩展 `mdna.close_rna_gap_from_anchors()`：可选接收唯一 `atom_id`、元素和 Å 坐标组成的环境重原子记录，要求调用方显式给出正数统一最小距离阈值；仅比较缺失残基原子。调用方可显式列出共价相邻的缺失/环境原子对以排除。重复 ID、氢/氘、无效坐标、未知排除对象和缺失阈值均会报错。
- 报告新增环境输入 SHA-256、候选最小环境距离和 `environment_clash` 拒绝计数。该阈值不按元素调整、不计入候选评分；环境距离只作严重重叠的几何粗筛，不代表范德华、力场或全结构冲突验收。
- 更新 `scripts/rna_pilot/evaluate_rna_gap_closure_loo.py`，只把目标链以外的 208 个重原子提供给求解器，避免将被遮蔽 G 的坐标泄露给候选生成。以 1.5 Å 统一阈值复算：搜索完整，220 次放置、33 个闭合候选，环境拒绝 0 个；前 25 个均有环境距离记录，首选候选最小跨链距离 2.6097 Å，缺失 G 重原子 RMSD 0.1826 Å。该阈值仅用于该次演示性筛查；目标链其余残基未纳入环境。
- 新增环境拒绝、显式共价排除、无效排除原子、阈值输入和氢原子拒绝测试。WSL `Ubuntu-22.04` Conda `base` RNA 缺口专项为 `10 passed, 2 warnings in 2.74s`；全套回归为 `126 passed, 2 warnings in 33.84s`，退出码 0。警告仍为 PyLk Cython 实现未编译并回退到 Numba。7 份更新的中文项目文档 STC 检查均为 0 error；机器报告的待确认项由作者按上下文判断。未安装依赖、未运行 MD 或远程计算。
- 代码、复算脚本、评估 JSON、缺口指南和项目交接状态均已更新。下一步优先建立按 PDB 条目/结构家族隔离的 RNA suite 来源集，之后做元素特异环境排斥与局部糖环/键角验证；再实现互补双股路径构建及 DNA 缺口闭合。

## 2026-11-03 续做：DNA Connector 间距修正与 1KX5 来源审计

- 根因：`mdna.nucleic.Connector.connect()` 将 `np.linalg.norm(start_frame - end_frame)` 用作路径间距。该 4×3 矩阵同时混合原点坐标和无量纲姿态轴。新增回归在原点相距 2 nm、末端绕 z 轴旋转 90° 时稳定复现旧输出间距 `0.566、0.566、0.869 nm`，并验证端点距离本身仍为 2 nm。
- 修复：默认直线路径改用两端原点欧氏距离除以锚帧间隔数作为 `frame_spacing`，并从上游锚帧初始化样条相位；原点重合或距离非有限时明确失败。相同测试检查首尾原点保持为 0 和 2 nm，三段间距均为 `0.667 nm`（容差 `0.01 nm`），且上游帧滚转能传递到首步扭转（34.286°）。该修复不处理末端轴姿态、原子端口共价距离或非默认用户控制点分支的 `0.34 nm` 固定间距。
- 新增 `tests/test_connector_geometry.py`，覆盖旋转末端的平移采样间距、上游相位传递和重合原点拒绝。WSL `Ubuntu-22.04` Conda base 全套回归为 `129 passed, 2 warnings in 42.64s`，退出码 0；两条警告仍是 PyLk Cython 未编译并回退到 Numba。
- 新增 `scripts/gap_benchmarks/audit_1kx5_dna_contexts.py` 和 `artifacts/gap_benchmarks/1kx5_dna_contexts.json`。Gemmi 0.7.5 对本地 PDB 记录的 SHA-256 为 `f950cc46449654c6b3352d5aac6338d85db02e4c38049c6fd414cae2d5c4a450`；作者链 I/J 各含 147 个标准 DNA 残基、146 条相邻 `O3'–P` 观测连接，均覆盖 15/16 种有向二核苷酸，缺失 `CG`；未发现缺端口原子或链内非连续标准残基对。`O3'–P` 范围分别为 1.5811–1.6169 Å 和 1.5734–1.6155 Å。
- 该 PDB 仍只代表一个核小体结构家族。上下文计数不等于构象 suite 库；未从该结构提取 DNA 模板、未构造盲测窗口，也未运行 MD。`DESIGN.md`、`PLAN.md` 和 `HANDOFF.md` 已记录当前结论与后续边界。

## 2026-11-03 续做：DNA 内部 suite 来源数据集

- 新增 `scripts/gap_benchmarks/extract_1kx5_dna_suites.py`，从本地 1KX5 结构提取内部连续标准 DNA 残基对。提取前排除两端化学态不同的残基对；要求实验重原子与显式 DNA 组件图吻合，并记录局部坐标、来源链/残基、组件哈希、上下游基帧变换、观察到的 `O3'–P` 距离和跨残基键边。
- 生成 `artifacts/gap_benchmarks/1kx5_dna_suites.json`：288 个 suite，覆盖 15/16 种 DNA 二核苷酸上下文，缺少 `CG`。这 288 个片段来自同一 PDB 条目的两条 DNA 链；两链是同一核小体结构家族的拷贝，不计作独立家族验证。
- WSL `Ubuntu-22.04` Conda `dip2` 运行提取脚本退出码 0。`dip2` 无 `pytest`；没有安装依赖。WSL Conda `base` 新增专项测试为 `2 passed, 2 warnings in 3.00s`；警告是 PyLk Cython 未编译并回退到 Numba。测试读取来源哈希绑定的数据集并检查局部基帧/键图完整性。全套回归为 `131 passed, 2 warnings in 36.68s`，退出码 0。
- DNA 数据目前只是来源可追溯的观察片段集；未接入通用 suite 消费者、未实现 DNA 缺口求解器、未形成结构家族隔离的盲测集，也不支持构象泛化或科学验收。未运行 MD。
- `PROJECT_ENTRY.md`、`PLAN.md`、`PROGRESS.md`、`HANDOFF.md`、`DESIGN.md`、RNA 缺口指南和跨阶段规格的 STC `for-document` 检查均为 0 error；`git diff --check` 退出码为 0。Git 仍显示既有 `mdna/modify.py` LF→CRLF 提示，本轮没有改动该文件。

## 2026-11-03 续做：DNA suite 显式帧路径筛选

- 新增 `mdna.DNAFragmentLibrary`，从 1KX5 JSON 读取标准 A/C/G/T 内部 suite。读取时检查来源哈希引用、组件模板 SHA-256、按 DNA 序列匹配的原子名称/元素清单和分子内键图、唯一跨残基 `O3'–P` 键及刚体变换；还检查已报告的 `O3'–P` 距离与坐标一致。缺失原子、错配键图、距离不一致和未覆盖序列均会明确报错。
- `place_suite()` 将一个观察 suite 放到调用方提供的 `(4,3)` 单碱基帧；`select_suite_path()` 根据显式的每残基帧和调用方设置的位置/旋转/共享残基 RMSD 限值，用确定性动态规划选择一条多 suite 路径。`path.to_report()` 记录输入帧哈希、来源哈希、限值和逐段残差。测试使用来自同一 1KX5 链的相邻 `TCA` 构象，验证两段路径残差及共享残基连续性。结果仍是分立 suite 放置，不是已合并的全原子链。
- 新增 `docs/guide/dna-suite-paths.md`。数据集帧通过四类碱基实测对照 `mdna.geometry.ReferenceBase`；此前轴排列未匹配，已修正为 `[b_D, b_L, b_N]` 顺序并重生成 1KX5 JSON。四类碱基的参考帧矩阵最大绝对差在 `2e-5` 以内（受 MDTraj float32 坐标精度限制）。
- WSL `Ubuntu-22.04` Conda base 专项测试 `12 passed, 2 warnings`；全套回归 `141 passed, 2 warnings in 43.61s`，退出码 0。两条警告均为 PyLk Cython 未编译并回退到 Numba。最终 6 份项目文档 STC `for-document` 检查为 0 error、216 warnings；诊断以建议为主，未据此改写既有科学内容。
- 未实现 DNA 片段坐标合并/导出、双锚闭合、环境冲突评分、跨结构家族验证或普适 DNA 构象泛化。1KX5 双链不是独立来源；阈值只能说明 API 参数合同，不能作为普适推荐值。未运行 MD。
- 下一步：新增共享原子一致性约束下的 DNA suite 坐标合并和 MDTraj/PDB 输出；随后用独立结构家族建立不泄露真值的 DNA 缺口基准，再实现 DNA 双锚求解。并行工作仍需补齐独立 RNA 构象来源、缺失二核苷酸 suite 和 RNA 几何/环境验收。




## 2026-11-03 续做：DNA suite 路径合并与 PDB 往返

- `DNAFragmentLibrary.assemble_suite_path()` 现验证 path 类型/来源清单、suite ID 与二核苷酸序列、原子清单/元素及键图。对相邻 suite 重复的共享残基，逐原子比较坐标并执行调用方设定的最大位移硬限值；不相容时拒绝，符合时保留先出现的坐标、不做平均。来源键长相对合并坐标的最大变化也受调用方硬限值约束。
- 新增公开类型 `DNAFragmentAssembly`，返回来源 suite IDs、合并重原子和键图、共享界面 RMSD/最大位移、最大来源键长变化，以及 5′ `P`/3′ `O3'` 开放延续端口。`to_mdtraj()` 核验每残基重原子清单和键图；`save_pdb()` 写出坐标并显式添加 `CONECT`，保持跨残基 `O3'–P` 连接。输出不添加端基或氢。
- 1KX5 同源路径回归覆盖两个连续 suite、三残基序列/重原子/拓扑，以及 MDTraj→PDB→MDTraj 往返中两条相邻 `O3'–P` 键的保留。测试首次通过显示来源 suite 抽样序列可能为 `AAT`，原先写死 `TCA` 的断言不成立；已改为由路径序列动态推导残基名，并加强跨残基连接数量/相邻性断言。该结果是单来源内软件往返，不是独立结构家族几何验证。
- TDD 记录：装配用例在实现前因 `assemble_suite_path` 缺失而按预期失败；新增顶层公开类型断言也先因 `mdna` 未导出 `DNAFragmentAssembly` 而按预期导入失败。完成实现/导出后，`tests/test_dna_fragment_placement.py` 为 `6 passed, 2 warnings in 6.20s`；全套 WSL `Ubuntu-22.04` Conda `base` 回归 `141 passed, 2 warnings in 40.23s`，退出码 0。两条警告均为 PyLk Cython writhemap/linkingnumber 未编译并回退 Numba。
- 更新 `docs/guide/dna-suite-paths.md`、`PROJECT_ENTRY.md`、`DESIGN.md`、`PLAN.md` 和本进度记录。未运行 MD、未安装依赖、未提交远程作业或代码。下一步：引入独立 DNA 结构家族，建立不泄露真值的 DNA 双锚缺口基准；并继续补齐独立 RNA 构象来源和元素特异局部几何/环境筛选。

## 2026-11-03 续做：通用 DNA suite 提取与 1BNA 候选留出库

- 将 `scripts/gap_benchmarks/extract_1kx5_dna_suites.py` 的入口改为接受任一本地 PDB 和显式/文件名推断的 entry ID。`1KX5` 默认输出保留 288 条 suite、15 种上下文，所有 suite 字段与重提取结果一致；JSON 解释字段更新为通用单条目说明，因此整个文件字节哈希变化，未覆盖现有 1KX5 工件。
- 从仓库现存 `mdna/atomic/ddd/1bna.pdb` 提取 `artifacts/gap_benchmarks/1bna_dna_suites.json`。PDB 头登记合成 B-DNA 十二聚体、X-ray diffraction 和 PDB 号 1BNA。来源文件 SHA-256 为 `4F74CCAFF0A1EDE01A2FB08184A0FC308BCEEB42FBE636A044515FB754A4C7D`；JSON SHA-256 为 `EE4800C6F567F972DB4F2CC5B1E294DEB4A4A19248EA85ABD05A15BB85626EA0`。共提取 18 个内部 suite、7 种二核苷酸上下文 `AA/AT/CG/GA/GC/TC/TT`；其中 9 种上下文未出现。观测 `O3'–P` 距离为 1.5898–1.6045 Å，均值 1.5962 Å。
- 数据只绑定 1BNA 单一 PDB 条目；链内多段和 suite 仍不是独立样本。没有据此宣称正式家族隔离或构象泛化。1KX5/1BNA 当前分别存库，尚未运行遮蔽真值缺口求解、标准碱基配对审计或盲测。
- 新增 1BNA 消费端测试：核对来源路径、源文件哈希、entry/suite ID、覆盖条目，并逐条验证原子键端点和刚体变换。`tests/test_dna_suite_extraction.py` 为 `7 passed, 2 warnings in 3.41s`。提取脚本用 WSL `Ubuntu-22.04` Conda `dip2`（Gemmi 0.7.5）运行；pytest 使用 Conda `base`。未安装依赖。
- 更新 `docs/guide/dna-suite-paths.md`、`PROJECT_ENTRY.md`、`DESIGN.md`、`PLAN.md`、`HANDOFF.md` 和本进度记录。下一步：核查 1BNA 的链方向、配对注册、缺口窗口和环境输入隔离，再用 1KX5 做模板来源、1BNA 做结构条目留出，实施单核苷酸 DNA 缺口闭合与几何报告。

## 2026-11-10 续做：DNA 单残基双锚原型与 1BNA 条目留出诊断

- 目标仍是沿项目既定阶段完成有来源、有明确支持边界的核酸路径构建与缺口闭合。开始时检查了工作树：既存修改涉及 DNA/RNA 生成、化学、几何、文档和测试，本轮保留这些内容，没有重置或覆盖其余改动。
- 新增 `mdna.close_dna_gap_from_anchors()`：目前只接收标准 A/C/G/T 的三残基片段（两侧锚加一个缺失位点），确定性枚举 1KX5 库中两段 suite 组合。调用方必须提供完整注册重原子锚、两侧基帧、几何硬阈值和正整数搜索预算。结果记录输入/来源哈希、端点位置/旋转残差、锚点偏差、链连接与回填后键长检查、候选分数、拒绝原因、搜索完备状态。最终装配恢复锚原坐标。环境冲突与碱基配对几何明确为 `not_evaluated`。
- 新增公开导出、专项测试及 1BNA 条目留出评估脚本。1BNA 结构审计确认 12 bp 的反平行互补配准；在训练上下文均有 1KX5 覆盖且侧翼 Watson–Crick 接触通过 3.5 Å 审计后，纳入 4 个缺口窗口。候选搜索只接收两侧锚基帧和完整锚重原子；模型候选配对接触筛查之后才读取遮蔽缺失残基坐标。
- 默认限值（平移 0.75 Å、旋转 12°、共享残基 RMSD/最大原子位移 0.8 Å、来源键长偏差 0.25 Å、锚原子位移 0.8 Å、锚连接长度偏差 0.25 Å，最多展开 10000 状态）下，4 个窗口的 A/B 单链均为 `no_solution_found`，配对候选均为 0。此结果只说明当前库与阈值下未找到解；不是结构接受，也不证明该家族里物理上无解。改变锚偏移阈值的敏感性运行是探索诊断，未覆盖正式产物或用作成功报告。
- 评估脚本在 WSL Conda `dip2`（Gemmi 可用）复跑；完整 pytest 在 WSL Conda `base` 执行，因为 base 有 pytest、dip2 无 pytest；反向环境差异为 base 当前无 Gemmi。没有安装依赖。新增锚重原子合同测试先按预期失败（旧实现静默丢弃注册原子），再通过显式检查缺失清单修复；DNA 留出与闭合专项最初为 `5 passed`。完整回归当时为 `148 passed, 2 warnings in 41.42s`，两条警告为 PyLk Cython 模块未编译并回退 Numba。脚本默认留出复跑写入 WSL `/tmp`，未覆盖仓库正式 JSON 工件。
- 新增 `docs/guide/dna-gap-closure.md`；更新 `PROJECT_ENTRY.md`、`DESIGN.md`、`PLAN.md`、`HANDOFF.md` 与本进度记录，明确 1BNA 失败诊断、接口合同和当前边界。未运行 MD、未安装依赖、未提交远程作业或代码，未向外发送数据。
- 2026-11-10 拒绝诊断增量：`DNAGapClosureResult` 现输出 `trial_metric_minima`、`trial_metric_evaluated_counts` 和 `assembly_rejection_reasons`。最小值按阶段记录，计数说明到达各阶段的组合数；不同指标最小值可能来自不同组合，不能拼成一个候选。1BNA A 链窗口 4 的 400/400 组合在起始锚原子位移门限被拒，最小偏移 1.045 Å；B 链窗口 6 的 650/650 组合被拒，最小偏移 0.907 Å。窗口 6 A 链在默认限值下有 1 个组合通过共享残基与末端锚门限，但连接偏差 0.282 Å 超过 0.25 Å。仅把该连接门限探索性改为 0.30 Å 后，该组合进入装配阶段，但因共享残基最大原子位移 1.242 Å（门限 0.8 Å）失败。这说明单独放宽连接阈值不能形成合格闭合；需要解析局部构象差异并设计锚固定的柔性/联合搜索。敏感性结果仅用于定位问题，不作为科学验收。正式 JSON 工件已重新生成，含上述默认流程的阶段指标与装配拒绝字段。
- 当前下一步：建立不参与 1BNA 留出的来源内阳性对照，并分解端点基帧、全原子锚形状、共享核苷酸与连接扭转的几何差异；再实现锚固定条件下的内部构象/联合双链搜索。扩大独立 DNA/RNA 结构来源与族级拆分后，才谈序列/化学泛化。
- 历史回归（2026-11-03）：WSL `Ubuntu-22.04` Conda `base` 为 `142 passed, 2 warnings in 40.11s`；两条警告为 PyLk Cython 未编译并回退 Numba。`1KX5` 重提取的 288 条 suite 与原 JSON suite 记录逐项相同；只有通用来源解释字段更新。未覆盖现有 1KX5 JSON。
- 本轮完整回归（2026-11-10）：WSL Conda `base` `149 passed, 2 warnings in 42.17s`，退出码 0。新增测试覆盖阶段近失指标、候选到达计数和装配拒绝原因。1BNA 正式留出 JSON 已按新结构重生成；默认配对候选仍为 0。

## 2026-11-10 续做：1KX5 来源内 DNA 缺口迁移对照

- 新增 `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer.py`。目标为 1KX5 chain I 的连续 `TCA`，遮蔽中间核苷酸并排除目标窗口的两条精确 suite；候选库从 288 条降为 286 条。脚本从原始 PDB 真实构建两端基帧和注册锚原子，不使用被遮蔽位点坐标生成候选；只有严格搜索与探索搜索结束后才读取真值，并按 solver 原排名计算 RMSD，不据 RMSD 重排候选。
- 严格默认限值下穷尽搜索结果为 `no_solution_found`、0 个闭合。探索诊断仅放宽 `max_shared_atom_displacement_A` 0.8→2.0 Å 和 `max_bond_length_deviation_A` 0.25→0.30 Å，得到 2 个候选；solver 排名首位候选对遮蔽残基的重原子 RMSD 为 0.371 Å。此高接近度依赖超过默认限值的局部几何，且目标、邻近模板仍属于同一 PDB/核小体结构家族；因此只算来源内协议诊断，不是严格阈值阳性对照、独立泛化或科学结构接受。
- 正式 JSON 为 `artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer.json`，新增专项测试 `tests/test_dna_local_transfer_diagnostic.py` 锁定排除目标模板、真值后置和验收边界。候选真值解封后再计算全原子及分组误差：首位候选碱基组 8 原子 RMSD 0.274 Å，糖/磷酸组 11 原子 RMSD 0.428 Å，19 原子最大偏差 0.604 Å；两候选这些坐标相同，但 solver 排名不同。该观察仅定位本例偏差，不足以推断普遍主导项。WSL Conda `dip2` 运行评估退出码 0；WSL Conda `base` 全量测试 `150 passed, 2 warnings in 41.15s`，退出码 0。两条警告仍为 PyLk Cython 未编译并回退 Numba。`git diff --check` 退出码 0，仅报告既有 `mdna/modify.py` LF→CRLF 提示。
- 更新 `PLAN.md` 与 `HANDOFF.md`。下一项优先工作：量化该窗口端点基帧、锚原子构象、共享核苷酸和跨残基扭转的误差贡献，明确默认闭合失败由哪些内部自由度主导；随后实现锚坐标固定的内部构象/联合双链搜索，并先在来源内受控例与独立条目留出上分别验收。不得用放宽阈值的 RMSD 作为成功结论。

## 2026-11-10 续做：1KX5 多窗口面板与同条目模板泄漏审计

- 新增固定 9 窗口 DNA 局部迁移面板，chain I 上按 16 个残基间隔预选三核苷酸窗口，覆盖 `TCA/GAT/TAT/CAT/CAG/GAA/GGA/ACA/CTG`。逐窗排除形成目标缺口的两条精确 suite；再成对运行第二套控制，额外排除 chain J 上相同残基编号的对应两条 suite。两轮求解都只读两端真实锚帧和锚重原子；缺失残基真值仅在两轮搜索完成后读取，且只用于后验评分。
- 精确 suite 留出在严格默认阈值下 1/9 窗口有解（`GAA`，1 个候选，RMSD 0.158 Å），放宽诊断下 2/9 有候选（另一窗口 `TCA` 有 2 个）。严格 `GAA` 候选使用 `1KX5:J:8-9` 和 `1KX5:J:9-10`，即另一链上相同残基编号的对应 suite。将其加入排除集后，`GAA` 严格和探索搜索均为 0 解；`TCA` 放宽结果仍为 2 解。该结果直接量化同 PDB 对应链构象泄漏，故严格低 RMSD 候选不构成独立阳性验证；跨链排除的 `TCA` 仍在同一核小体家族，不能代表跨家族泛化。
- 新增 `scripts/gap_benchmarks/evaluate_1kx5_dna_gap_local_transfer_panel.py`、`tests/test_dna_local_transfer_panel.py` 和正式工件 `artifacts/gap_benchmarks/1kx5_dna_gap_local_transfer_panel.json`。通用单窗口评估接口新增额外 suite 排除项，并将其写入来源可追踪报告。新增专项测试先因工件不存在而按预期失败，面板生成后通过。最终代码/工件全量回归（WSL Conda `base`）为 `151 passed, 2 warnings in 40.35s`，退出码 0；两条警告仍为 PyLk Cython 未编译并回退 Numba。最终 `git diff --check` 退出码 0，仅报告既有 `mdna/modify.py` 的 LF→CRLF 提示。
- 更新 `PLAN.md` 与 `HANDOFF.md`。下一项先引入非 1KX5 核小体家族的 DNA 构象来源，以 1BNA 继续做条目留出并再次核查跨来源缺口闭合；在解决来源泄漏与正例不足前，不据当前同条目结果调整科学支持声明。随后再汇总多个窗口的锚原子、局部基帧与连接扭转诊断，设计锚固定柔性/联合双链搜索。

## 2026-11-10 续做：1BNA 模板到 1KX5 的跨条目缺口评估

- 新增 `scripts/gap_benchmarks/evaluate_1bna_to_1kx5_dna_gap_panel.py`，以本地 1BNA 提取的 suite 作为唯一模板，按 SHA-256 核对模板 PDB、目标 PDB 和两个 suite 数据集；目标 1KX5 的模板中不含任何 1KX5 suite。完整报告覆盖 9 个固定目标窗口：`GAT`（GA/AT）和 `GAA`（GA/AA）因上下文覆盖而进入搜索；另 7 个窗口显式标记为 `unsupported_template_context` 并列出缺失上下文，不被伪装成几何搜索失败。
- 对两个覆盖窗口各运行三种策略：严格默认限值；只放宽共享原子位移/来源键长偏差；探索性放宽早期旋转至 20°、锚原子位移至 1.25 Å。三种策略均无闭合候选。GAT 的起始锚原子位移最小值为 1.141 Å（默认上限 0.8 Å）；GAA 的端点旋转最小值为 16.972°，敏感性运行放宽旋转后末端锚原子偏移最小值仍为 2.048 Å。不同门限指标最小值可能来自不同组合，不能拼接成可行候选。结果说明当前 1BNA 小型构象库对该 1KX5 目标不可直接迁移；不说明一般 DNA 不可解，也未证明模型准确性。
- 新增正式工件 `artifacts/gap_benchmarks/1bna_to_1kx5_dna_gap_panel.json` 和专项测试 `tests/test_dna_cross_entry_gap_panel.py`。专项测试先因正式报告缺失而失败；跨条目脚本生成覆盖清单后专项测试通过。最终代码、测试和 9 窗口工件的 WSL Conda `base` 全量回归 `152 passed, 2 warnings in 41.37s`，退出码 0；警告仍为 PyLk Cython 未编译并回退到 Numba。`git diff --check` 退出码 0，仅报告既有 `mdna/modify.py` LF→CRLF 提示。
- 下一步需扩大有来源可追溯的 DNA 构象库，优先纳入新 PDB 条目与不同环境的标准双链 DNA，并按条目/结构家族拆分来源；目标是覆盖更多二核苷酸和扭转构象，再复评 1BNA→1KX5 失败窗口。达到可重复的跨来源几何正例前，不应调宽正式阈值或宣称支持可靠 DNA 闭合。

## 2026-11-10 续做：3SV3 来源纳入与多源模板覆盖对照

- 扫描仓库已有坐标文件，发现 3SV3 和 4C8M 两个 DNA 聚合酶复合物。先在 WSL `/tmp` 做同一提取器预筛：3SV3 得 17 个内部标准 DNA suite、8 种上下文；4C8M 得 15 个、8 种上下文。两者是相近 Taq DNA polymerase 实验体系，本轮只纳入 suite 数更多的 3SV3，4C8M 暂不纳入正式库，也不将两者当独立家族。3SV3 PDB 标题标注聚合酶与人工碱基对；提取器只保留标准 DA/DC/DG/DT、连续且原子/键合同完整的 suite。正式工件 `artifacts/gap_benchmarks/3sv3_dna_suites.json` 绑定源 `mdna/atomic/artificial_basepair/3sv3.pdb` SHA-256。
- 将跨条目面板评估扩展为可合并多份来源 suite JSON，并校验每个来源坐标 SHA-256、拒绝含目标 1KX5 的模板集、把未覆盖上下文逐窗标记。基线 1BNA 为 18 suite/7 种上下文；1BNA+3SV3 为 35 suite、上下文并集 13/16。固定 1KX5 九窗口中，合并库让 6 窗进入几何搜索，3 窗明确因为 `TA`、`AG` 或 `CT` 上下文缺失而拒绝；六窗严格、装配限值探索和早期门限敏感性搜索都为 0 候选。覆盖提升没有形成跨条目闭合成功；失败仅说明当前两来源与门限未产生候选，不证明广义无解。
- 新增合并评估工件 `artifacts/gap_benchmarks/1bna_3sv3_to_1kx5_dna_gap_panel.json`，基线仍为 `artifacts/gap_benchmarks/1bna_to_1kx5_dna_gap_panel.json`；更新 `tests/test_dna_cross_entry_gap_panel.py` 验证来源隔离、9 窗覆盖/拒绝清单与非验收边界。最终 WSL Conda `base` 全量回归为 `153 passed, 2 warnings in 41.37s`，退出码 0；两条警告为 PyLk Cython 未编译并回退 Numba。最后 `git diff --check` 通过（仅既有 `mdna/modify.py` LF→CRLF 提示）。
- 下一步：增加与 Taq 聚合酶体系不同的实验来源/结构家族，优先找标准双链、核小体或自由 DNA 的互补上下文和局部构象多样性；按来源家族构建训练/留出，而非只扩充 suite 数。随后检查 1BNA+3SV3 对各窗口的拒绝阶段，针对锚构象/端点姿态/连接几何开发候选改进；先获得跨家族盲化正例再讨论科学支持矩阵。

## 2026-11-10 续做：1WQY 标准 DNA 来源和三来源闭合面板

- 依据官方 RCSB PDB 页面核验并下载 1WQY 坐标。条目登记为标准合成 B-DNA 十聚体，X-ray 2.00 Å，标题记载 D2O 晶体条件；关联原始论文报告水合层的中子衍射研究。将文件 `artifacts/gap_benchmarks/1wqy_source.pdb` 保存到仓库，SHA-256 为 `beb6100b7a1fb2e21989b73596c1f533aba8208b4e63ba6fbeb2640ded33a880`。来源、文献 DOI、官方用数政策、复算命令和解释边界汇总在 `artifacts/gap_benchmarks/README.md`。
- 用既有 `extract_1kx5_dna_suites.py` 在 WSL `Ubuntu-22.04` Conda `dip2` 中从两条标准链提取 14 个通过原子、组件键图、刚体帧和 `O3'–P` 连接检查的内部 suite，覆盖 6 种上下文。这里两个链是同一 PDB/晶体结构的两条链，不作为独立家族。测试新增来源 SHA、entry ID、套件数量/覆盖和每个套件完整性断言。
- 将 `1wqy_dna_suites.json` 合并进既有 1BNA+3SV3→1KX5 九窗口评估。三源合计 49 个 suite、上下文并集 14/16；7 个目标窗进入搜索，CAG 因 `AG`、CTG 因 `CT` 缺失而标为 `unsupported_template_context`。七个已搜索窗口在严格默认、装配门限探索及早期门限敏感性下都是 0 候选。相比 1BNA+3SV3，新增 `TA` 上下文让 TAT 从不支持变为可搜索，但没有产生闭合候选。该结果说明库覆盖改进，不说明闭合算法已经工作、结构准确或家族泛化。
- 新工件：`artifacts/gap_benchmarks/1wqy_source.pdb`、`1wqy_dna_suites.json`、`1bna_3sv3_1wqy_to_1kx5_dna_gap_panel.json`。`tests/test_dna_suite_extraction.py` 和 `tests/test_dna_cross_entry_gap_panel.py` 共 11 项专项测试通过；完整 WSL Conda `base` 回归 `155 passed, 2 warnings in 40.55s`，退出码 0。两条警告仍是 PyLk Cython 未编译、回退到 Numba。首轮裸 `pytest` 因脚本启动方式未纳入仓库根目录而在收集时失败；改为从项目根目录调用 `python -m pytest` 后通过。末次 `git diff --check` 仅显示既有 `mdna/modify.py` LF→CRLF 提示。
- 从新增面板的严格默认诊断看，七个可搜索窗中六个的所有展开组合均在起始锚重原子偏移门限（0.8 Å）被拒；各窗最小值仍为 1.141–2.660 Å。GAA 的 4 个组合起始锚偏移最小 0.696 Å，但全部在端点帧门限拒绝，最小旋转残差 16.073°（默认上限 12°）。这些分阶段最小值只定位当前首要几何门槛，不能拼成可行候选，也不表明可将阈值放宽。
- 下一步：针对 7 个进入搜索的面板窗口汇总阶段拒绝诊断，检查目标与模板的两端锚原子形状、基帧旋转和跨 suite 扭转残差，并用结构家族隔离的另一目标条目建立盲化正例/阴性集。暂不放宽正式阈值；若仍无正例，先改进候选构象表达或采用锚固定内坐标/联合双链搜索，再决定支持矩阵。DNA 环境冲突与配对几何仍未评估。

## 2026-11-10 续做：119D 补足 DNA 上下文并复核几何门槛

- 官方 RCSB 元数据核查 119D 为合成标准 B-DNA 十二聚体 `CGTAGATCTACG`，2.25 Å X-ray，两个 DNA 链和一个半占有 Mg²⁺、无蛋白复合物；下载坐标 `artifacts/gap_benchmarks/119d_source.pdb`，SHA-256 `ab465453c78dcd549d2ed7ac9bdac1af505452b3770c3f98ea6ab21274c86611`。原始论文与来源/复算说明已写入 `artifacts/gap_benchmarks/README.md`。
- WSL `dip2` 使用既有 DNA suite 提取器得到 18 条标准内部 suite、8 种上下文，含 AG/CT。和 1BNA、3SV3、1WQY 合并后共 67 条 suite、覆盖 16/16 种标准有向二核苷酸上下文；没有把单个条目的两条链当作独立家族。
- 四源跨条目评估重新运行后，原固定 1KX5 九个窗口全部能进入搜索，但严格默认、装配门限探索和早期锚/旋转门限敏感性均为 0 候选。严格默认下，9 个窗口均有起始锚原子位移拒绝；CAG 另有 2 个组合因末端帧拒绝，GAA 另有 4 个组合因末端帧拒绝。最小分项残差来自不同组合，不能合并成虚构候选。序列覆盖不再是这些窗口未进入搜索的原因，主要仍是刚性片段与锚局部构象/朝向不匹配。
- 只读检查 WSL `md-env`：OpenMM 8.3.1 可加载 `amber14-all.xml` 和 `amber14/tip3p.xml`，注册表含 DA/DC/DG/DT 模板；列出 Reference、CPU、CUDA 平台。没有建立模拟体系、最小化或运行 MD；本阶段可先做全锚刚体拟合与几何诊断，是否需要物理势能优化待局部构象方案明确后判断。
- 新测试覆盖 119D 来源哈希/18 suite/AG-CT 上下文/组件合同，以及全上下文九窗无候选状态。两份专项测试共 `13 passed, 2 warnings in 4.35s`；该阶段 WSL Conda `base` 完整回归 `157 passed, 2 warnings in 41.06s`，退出码 0。警告仍为 PyLk Cython 模块未编译、回退到 Numba。
- 下一步：在固定盲化面板上比较当前基帧对齐与全锚重原子 Kabsch 对齐；重新计算锚固定后的共价键长、共享缺失残基一致性、端点位置/方向和环境冲突。只把通过预先登记几何硬门槛的结果作为候选，再决定接入求解器；候选产生后以独立结构家族评估，阈值不随留出真值调参。

## 2026-11-10 续做：全锚刚体拟合不能单独闭合 DNA 缺口

- 新增 `scripts/gap_benchmarks/diagnose_dna_anchor_fit_modes.py`，在与前面一致的 1KX5 九窗口面板上，对四源库 164 对 suite 组合分别计算当前基帧放置和左右锚完整重原子 Kabsch 刚体拟合。计算代码只取 1KX5 上游/下游锚残基坐标，不以缺失中间残基坐标生成候选；输出 `artifacts/gap_benchmarks/dna_anchor_fit_comparison.json`。
- 全锚 Kabsch 在九个窗口均降低了“最大锚点原子拟合残差”的中位数：基帧放置为 2.37–5.06 Å，全锚拟合残差为 0.87–1.78 Å。但 164 对组合中没有一对通过现有几何硬门槛。163 对的首个拒绝为两个独立锚拟合产生的缺失残基中间帧不一致，1 对先在共享残基几何失败；按非互斥计数，164/164 对均超过共享残基 RMSD 或最大位移门限，30 对另超过 pinned 键长门限，30 对另超过锚连接长度偏差门限。故问题需要缺失区构象变形/联合优化，不能只用另一种刚体对齐替代。
- 新测试 `tests/test_dna_anchor_fit_diagnostic.py` 检查 proper row-vector Kabsch 刚体变换恢复、报告来源与 164 对完整计数、无阈值更改和无候选事实。专项回归 `2 passed, 2 warnings in 6.84s`；全套 WSL Conda `base` 回归已复跑并为 `159 passed, 2 warnings in 43.82s`，退出码 0。两条警告为 PyLk Cython 未编译、回退到 Numba。最终 `git diff --check` 通过，仅报告既有 `mdna/modify.py` LF→CRLF 提示。
- OpenMM 环境可行性进一步实测：在 WSL `md-env` 中读取 119D 标准 DNA、删除非 DNA 组分、调用 Amber14 添加氢，并成功建立含 760 个粒子的 `System`；`amber14-all.xml` 加 `implicit/gbn2.xml` 也可加载。没有建立积分器、势能最小化、模拟轨迹或外部作业。此证据只说明标准 DNA 的本地力场模板和 GBn2 文件可用，不是系统稳定性/参数质量验收。
- 下一步：设计锚原子固定的缺失位点局部优化原型。模板候选/优化输入仍需盲化；先确保缺失区残基键图、端点连接、糖/骨架几何和手性通过硬门槛，再检查目标邻域冲突。固定 1KX5 面板只作为算法开发集；首次调好后要在排除模板来源结构家族的独立条目上复测，并按证据更新支持边界。


## 2026-11-10 续做：Amber14 固定坐标局部最小化探针

- 新增 `scripts/gap_benchmarks/probe_amber_anchor_restraints.py`，用项目现有 `119d_source.pdb` 检查本机 WSL `md-env` 的 Amber14/GBn2 参数化和零质量固定粒子机制。脚本默认只在内存操作，记录源 SHA-256、随机种子、粒子计数、能量、固定原子漂移和目标重原子移动，不写坐标、不运行轨迹。
- OpenMM 8.3.1 / MDTraj 1.10.3 可用 Reference、CPU、CUDA 平台。Reference 100 次迭代结果：24 个 DNA 残基、760 粒子；chain A residue 7 DT 32 粒子可动，其他 728 粒子最大坐标漂移 0；目标重原子最大移动 0.000189 nm。势能从 −17674.166 升至 −17670.481 kJ/mol。CPU 复算结果相同至报告精度。Python 随机种子设为 0 后连续两次 Reference 运行的初末势能完全相同。
- 探针修复了一个脚本错误：`Modeller.addHydrogens()` 会重建拓扑，不能跨调用保留旧 Residue 对象引用；改为按链 ID 和残基 ID 重新定位。之后还修正目标重原子枚举；位移指标现在按元素筛选目标重原子，而固定粒子计数覆盖全部非目标粒子。
- 软件/环境结论有限：Amber14 可参数化该标准 DNA 结构，固定粒子精确不动且计算可复现；但当前目标残基移动极小、势能上升，不能称优化有效或用于缺口闭合。后续先解释 HBonds 约束下能量变化并做可控扭转扰动的阳性恢复试验，再接入求解器。未安装软件、未运行 MD 轨迹、未写回结构。全库回归最近一次为 WSL Conda `base` 的 `159 passed, 2 warnings`（在该纯探针脚本增量之前）；本轮直接运行 WSL 探针并完成重复性对照，`git diff --check` 待最终复核。
## 2026-11-19 新 Goal：开放随机 3D 路径急弯对照

- 新 Goal 状态 active。活动计划见 `docs/superpowers/plans/2026-11-19-open-path-qc.md`；现有工作树和历史记录保留。
- 新增 `regularize_open_path()`、可选 `make(path_deviation_nm=...)` 和 `measure_open_chain_geometry()`，以及曲线/原子共用的基准入口。结构技能映射、支持范围和命令见 `docs/guide/open-path-bend-qc.md`。
- Windows 使用已有 Python 和 NumPy/SciPy 运行 5 项专项单测。合成随机路径种子 20261119：81 点下最大转角 79.45°→40.95°，等弧长比例抽样最大偏移 0.5185 nm，两端零位移，弧长 14.2604→12.7668 nm；48、161、401 点复测方向一致。工件 `artifacts/gap_benchmarks/open_path_bends_curve.json` 和 `.png`。
- 原子级对照未运行：Windows 缺 MDTraj；现有 Ubuntu-22.04 被沙箱拒绝访问，自动审批两次超时。人工拓扑测试只验证检查器能区分缺键、键长、键角与近接触。未得到真实 DNA 原子改善证据；上一次全量回归属于旧工作树记录。
- 下一步：从可运行的项目环境执行 `python -B scripts/gap_benchmarks/evaluate_open_path_bends.py --output artifacts/gap_benchmarks/open_path_bends_atomic.json`，先检查 `post_rescale_max_frame_shift_nm`，再比较三组逐链链接和接触指标。若只改善路径，则需研究原子片段选择或受约束几何优化，保持本基准不变。随后完成新全库回归。

## 2026-11-19 续做：真实 DNA 原子对照完成，三组均未通过筛查

- WSL Ubuntu-22.04 已用同一 48 bp 合成序列运行公开 make() 路径构建。原子数据与逐链失败分类已保存到 artifacts/gap_benchmarks/open_path_bends_atomic.json。该次执行解决了前一记录的环境阻塞。
- 与原始曲线相比，平滑后的最大帧间转角 98.62→45.17°、近接触 183→23、最大 O3′–P 14.38→7.71 Å。按 1.30–2.00 Å 宽松诊断区间，直线/原始/平滑分别有 70/70/67 条越界（各 94 条拓扑键且无缺键）。三组均未通过。按序列长度缩放后末端偏移 1.497 nm，超过输入平滑预算 0.90 nm；JSON 单独报告这一事实。
- 新全库回归：WSL 165 passed, 2 warnings in 37.65s；两条为已有 PyLk Cython 回退提示。Windows 专项 6 项通过。测试通过与模型筛查失败分别成立。
- 下一步：以直线为低曲率对照，按相邻碱基步/链向定位模板连接误差，并评估保留糖、碱基局部几何的连接重建。固定该基准再验证改善，随后推进 RNA 与独立留出缺口。

## 2026-11-19 续做：直线 DNA 的 16 种连接故障定位

- 新增 scripts/gap_benchmarks/audit_straight_dna_steps.py，用 17 bp 合成序列让每条链覆盖全部 16 个有向相邻碱基步各一次。逐条 O3′–P 检查新增物理链方向下的残基名。两种空间方向的直线模型，同一步最大距离差 0.0000039 Å，排除本对照中的空间朝向效应。
- 10/16 种步在两条链上均超出 1.30–2.00 Å；典型 AG=0.365 Å、CT=2.416 Å。原始帧间间隔 0.3400–0.3454 nm；在固定这些间隔和刚性模板时，以 0.25° 网格扫描单一全局扭转，39° 为按越界数及最大超差排序的最优样点，仍有 6/16 越界。扫描公式用实际帧扭转重算时与直接量测差低于 2e-15 Å。结果只覆盖固定模板和采样网格，未宣称所有连续扭转或其他装配策略无解。
- 原子报告 artifacts/gap_benchmarks/straight_dna_step_audit.json。几何及构建专项 WSL 12 项通过，2 条既有警告；后续增加的扫描分支已实跑生成报告。未把扫描角度改成默认。候选开发优先引入随碱基步变化的磷酸连接构象，保留糖与碱基结构，再比对直线和固定随机曲线上的连接、近接触及路径偏差。

## 2026-11-19 续做：固定糖环和碱基的磷酸连接探针

- 实现 scripts/gap_benchmarks/probe_rigid_phosphate.py：固定 O3′、O5′ 和所有其他原子，只把 P/OP1/OP2 作为刚性组绕 O5′ 转动。用两球相交判断能否达到 1.60 Å 诊断靶值；可达时取使 P 移动最小的方向。此动作不改拓扑，保留组内几何和 O5′–P 距离，但未约束连接角、扭转、近接触或位移上限，不是生产修复器。
- WSL 四组实跑，完整工件 artifacts/gap_benchmarks/rigid_phosphate_probe.json。固定原子的最大位移均为 0 Å；可达连接的最大靶值误差低于 0.000005 Å。16 步直线：20→0 距离超限，但近接触 0→2，筛查失败。重复序列直线：70→0 超限，近接触仍为 0，通过现有宽松筛查。原始曲线：70→18 超限、183→181 近接触。平滑曲线：67→13 超限、23→25 近接触。两条曲线的剩余连接在固定锚点下不可到达靶值。
- Windows 三项专项测试通过（可达性与刚性保持、不可达、反平行边界）；WSL 实跑工件已核对；未复跑全库。未改变正式构建入口。后续先在可达集合上纳入键角与近接触联合选取，再用显式路径容差或附加骨架自由度尝试不可达连接。

## 2026-11-19 续做：磷酸取向搜索加入角度与近接触

- 在上一轮最近取向基础上，加入两角度 24×24 网格搜索及三轮逐组选择。保持 O3′–P 距离靶值、磷酸组内几何和固定原子位置，优先减少重原子近接触，再降低三个键角的诊断超差，最后缩小位移。搜索失败与固定锚不可达分别标记。
- 对照工件 artifacts/gap_benchmarks/rigid_phosphate_search.json。16 步直线的近接触从 2 降为 0，但 18/32 可达键仍超出角度窗口。平滑曲线的近接触从 25 降至 14，13 键不可达，42/81 个可达键仍有角度超差。四组均未通过组合诊断；固定原子零位移，平滑曲线的磷酸最大移动 4.02 Å。结果不作为正式修复。
- 两个专项文件在 WSL 共 11 项通过。下一步先为固定锚下不可达的连接量化最小所需锚位移，并预先登记位移上限；仅在预算内尝试引入额外骨架自由度，同时核对变动前后的角度与近接触。

## 2026-11-19 续做：0.50 Å 锚点预算与连续可达性

- 磷酸探针新增 O5′ 达到靶值所需的自由平移下界，以及绕 C4′–C5′ 转动时的连续可达范围。先用下界排除超预算连接，再对余下连接以 1° 网格尝试 O5′ 转动，保持 C5′–O5′ 键长和 C4′–C5′–O5′ 键角。糖环和碱基固定；0.50 Å 预算仅用于 O5′，不约束磷酸原子位移。
- 平滑曲线 13 条原不可达连接恢复 4 条，O5′ 实际移动 0.048–0.483 Å。余下 9 条：6 条自由平移下界就超过 0.50 Å，3 条在该轴的连续运动范围内不可达。该面板无连续可达但 1° 网格漏检的案例。原始曲线恢复 4/18，剩余 11 条超平移预算、3 条受轴限制。
- 平滑曲线近接触 14→12；可达但键角超差 42→46，表示新增 4 条均没有同时通过键角窗口。四组仍未通过组合筛查。工件 artifacts/gap_benchmarks/bounded_o5_probe.json；Windows 7 项专项测试通过，WSL 四组基准实跑成功。下一步应加入额外受约束骨架自由度，并用真实连接构象定义角度和扭转靶值；继续加密单一 O5′ 角度网格无法解决本组剩余病例。

## 2026-11-19 续做：用实验 DNA/RNA 连接复核角度与扭转

- 将三个连接角与四个有符号扭转接入共享几何 QC；加入缺原子、退化几何和 ±90° 符号专项检查。WSL 读取 119D、1WQY、4U3L 本地结构，共 54 条完整连接，无坐标筛除。三组均未超出既有三个角度诊断窗口；证据覆盖这三份局部结构，不替代化学类别的角度词典。
- 使用 119D/1WQY 的 40 条 DNA 连接，计算合成探针到最近参考的四角联合周期 RMS 距离。平滑对照调整前后 P90 47.73°→53.39°；覆盖 16 步的直线对照 P90 34.97°→60.17°。这一描述量未按序列配对、未参与搜索，说明应在候选评分中显式处理扭转。
- 可复算工件：artifacts/gap_benchmarks/bounded_o5_with_torsions.json 和 backbone_reference_audit.json，记录来源哈希与逐连接数据。14 项 Windows 专项检查通过。下一步先冻结按 DNA 步及可用构象分组的参考策略，在保持位移和近接触约束下加入扭转候选评分，并另用未参与评分的结构检查。
- 当前代码的 WSL 全量回归：173 passed, 2 warnings in 40.38s；警告为既有 PyLk Cython 回退。

## 2026-11-19 续做：标准 DNA 扭转评分的条目隔离对照

- 磷酸探针新增可选按有向碱基步匹配的四角周期 RMS 扭转评分。保持基线每组最大位移上限，逐次更新不增加局部近接触或键角超差；仍沿用 0.50 Å O5′ 预算。119D 参与评分，1WQY 只用于评估，只有两个有向步重合。未改变正式构建接口。
- WSL 四组复跑并保存 artifacts/gap_benchmarks/torsion_ranked_probe.json。对 119D，平滑曲线中位偏差 46.10°→42.26°；对 1WQY（22/94 可评），24.92°→30.61°，P90 不变。两组直线的 1WQY 偏差不变，原始曲线中位偏差升高。平滑曲线仍为 12 对近接触、9 条不可达。结论是当前单条目扭转靶值未带来跨条目收益。
- Windows 两个专项测试文件共 15 项通过；WSL 完成端到端四组搜索，未重跑全库。继续按固定流程推进：先扩大结构家族隔离的参考覆盖、统计不同构象，再给剩余急弯启用与路径容差联动的骨架自由度。

## 2026-11-19 续做：O3′ 与 O5′ 共用位移预算

- 在 O5′ 单轴找不到候选时，允许 O3′ 绕上游 C4′–C3′、O5′ 绕下游 C4′–C5′ 转动。两个原子的位移之和上限仍为 0.50 Å；按 1° 网格取位移和最小的可达组合，随后沿用磷酸取向筛查。该预算不约束磷酸组最大位移。保留两个锚点与糖的相应键长和键角；不动糖环、碱基和帧中心。
- WSL 固定四组实跑并生成 artifacts/gap_benchmarks/bounded_dual_anchor_probe.json，与未加入扭转排序的 bounded_o5_with_torsions.json 基线配对。原始曲线不可达 14→13，平滑曲线 9→7；三条新增候选都仅用了 O3′ 转动（0.327、0.489、0.374 Å）。平滑曲线近接触 12→11，但超角度窗口计数 46→48，表示两条新增候选仍未满足角度筛查；两组直线不变、四组均未通过组合诊断。非参与原子最大位移 0 Å。Windows 专项 9 项通过。
- 平滑曲线剩余 7 条中，6 条的自由位移下界已超预算，1 条在当前双轴 1° 网格未找到可行解。下一阶段需要检验路径/帧分配本身，或引入有明确定义的更多骨架自由度；不应把仅闭合距离的结果提交为成品。

## 2026-11-19 续做：固定端点的双链帧平移对照

- 新增 scripts/gap_benchmarks/probe_frame_translation.py。只平移碱基对帧，不转动两条链中的模板；两端固定，每个内帧最多相对已构建路径移动 0.50 Å（0.05 nm，数值容差约 1e-8 Å）。用两条链的距离可达下界求候选，再执行相同双锚修复并复核。该预算以构建后路径为基准，不修正 make() 原有的序列长度缩放。
- WSL 四组复测。平滑曲线的代理目标 33.57→23.13，但实际不可达 7→9、近接触 11→23。平移缩至四分之一时仍为 9 条不可达、13 对近接触；其他两个缩放比例也没有同时改善。原始曲线全量位移的不可达 13→15、近接触 141→177；两组直线无需位移。按不可达、近接触、可达但角度超差三项均不增加且至少一项更少的规则，拒绝全部非零位移候选。
- 工件 artifacts/gap_benchmarks/frame_translation_probe.json，Windows 两项专项检查通过，WSL 四组已实跑。该结果排除当前只依赖距离下界的平移法，不能排除带朝向调整、碰撞感知或不同自由度的联合方案。已定义下一项：按构建后曲线逐段识别实际帧切线/转角，比较保持端点时的切线重估方案，再推进标准 RNA 及独立补缺面板。

## 2026-11-19 续做：固定路径中心的帧朝向对照

- 新增 scripts/gap_benchmarks/probe_frame_orientation.py。固定全部帧中心和首末帧，用相邻弦方向的角平分线重估切线；以最小刚体旋转更新整组基向量。冻结窗口跨度（1/2 个帧）和旋转上限（5°/15°/30°）形成六组候选。每次用真实原子构建后再执行相同双锚探针。
- WSL 四组复跑，工件 artifacts/gap_benchmarks/frame_orientation_probe.json。两组直线没有变化。平滑曲线中，跨度 2、上限 15°：不可达 7→5、近接触 11→7、可达但角度超差 48→46；上限 30° 时分别为 6、3、45。全部帧中心位移恰为 0；这项约束以已经构建的中心线为基准。原始曲线虽有候选同时降低不可达和近接触，但所有候选的角度超差计数都增加。
- 全部候选仍未通过组合诊断；固定中心的朝向修正仅在本平滑路径上显示有用的改进，不设为默认。新增专项两项通过（固定端点与中心、右手旋转、直线不变）。下一轮先推进标准 RNA 的路径/补缺独立验证，同时保留当前 DNA 对照作为几何回归；再评估朝向、碰撞和骨架连接联合求解。

## 2026-11-19 续做：标准 RNA 的跨条目路径与补缺

- 从 RCSB 下载两份合成 RNA 实验坐标：[1RNA](https://www.rcsb.org/structure/1RNA) 与 [157D](https://www.rcsb.org/structure/157D)，哈希记在逐条报告。新增 scripts/rna_pilot/evaluate_1rna_transfer.py，按条目和哈希隔离参考模板；补缺只传两端帧、原子和非目标链重原子，遮蔽残基坐标在排序后用于量测。显式帧路径对照则有意提供全部目标帧，分别报告。
- WSL dip2 实跑：原离子系列库覆盖 4/16 个有向步，1RNA 24 窗和 157D 20 窗全部缺少上下文；完整链均被 5′ 端基覆盖门槛拦截。加入 1RNA 的 22 个内部片段后（5/16 步），157D 仍无覆盖窗口。
- 逆向留出中，将 157D 的 18 个内部片段加入离子系列库（10/16 步），且排除 1RNA，1RNA 24 窗全部覆盖，但 24 个路径装配全部被拒，24 个双锚缺口全部为 no_solution_found。内部扩充未尝试完整链端装配。结果首先支持按覆盖缺失与几何失败分开报告；还不能宣称可跨来源重建。下一步定位 24 窗首个失败阶段，并用不依赖目标坐标拟合的局部骨架自由度复测。
- 主工件 artifacts/rna_pilot/gap_benchmarks/1rna_transfer_plus_157d.json；其余同目录保留原库与逆向覆盖对照。复算：conda run -n dip2 python -B scripts/rna_pilot/evaluate_1rna_transfer.py --entry 1RNA --supplement 157D。四次基准已实际运行；未改默认 API，未重跑全库。

## 2026-11-19 续做：定位 1RNA 拒绝阶段与固定锚复核

- 新增 --sensitivity 诊断，原限值原样保留。24 个严格路径窗口全部在下游帧残差被拒；分别放宽平移 0.5→1 Å 或旋转 6→20°，仍均无路径。严格缺口搜索按展开状态计：169 次锚位移、130 次末端帧、6 次锚连接和 4 次装配拒绝；非窗口计数。
- 仅将锚点原子偏移上限 1→2 Å，6/24 窗口返回 17 个候选；部分候选重原子位置相同，不是 17 个独立解。遮蔽残基直接坐标 RMSD 0.391–0.992 Å（20 或 22 个共同重原子）。无阈值改动接入默认 API。
- 将这些候选的实验锚点精确恢复后重新量测，O3′–P 为 1.207–1.849 Å，两个相邻键角测到 152.4° 或低至 81.1°，说明单纯放宽搜索容差会混入不合格原子坐标。17 个候选均无片段内 2 Å 重原子近接触；其中 9 个重复计数候选同时通过当前宽松距离和三个键角窗口。该诊断未验证手性、密度或完整环境。下一步优先设计真正固定锚点的装配或受约束修复，再用独立验证集复核。
- 本机 WSL dip2 实跑，工件 artifacts/rna_pilot/gap_benchmarks/1rna_transfer_plus_157d_sensitivity.json。复跑：conda run -n dip2 python -B scripts/rna_pilot/evaluate_1rna_transfer.py --entry 1RNA --supplement 157D --sensitivity。未重跑全库。

## 2026-11-19 续做：RNA 接口返回精确锚坐标

- 新增可选 pin_anchor_coordinates。装配后用观测坐标替换两个锚点的全部模板原子，缺坐标即拒；复核所有受影响键相对装配长度变化，再按来源片段检查最终 O3′–P 键。环境筛选在该过程之后。默认保持兼容；此实现是固定边界后的筛查，没有优化候选。
- WSL 11 项 RNA 补缺专项通过（2 条既有警告）；1RNA 探索性 2 Å 筛选复算：原 17 个候选中仅 2 个 UAA 窗口各留 1 个，拒绝 15。两个遮蔽残基 RMSD 0.391、0.432 Å（各 22 重原子），片段内无 2 Å 近接触，但各有一处 O3′–P–O5′ 角低于 90° 的旧诊断下界（86.6°、87.6°）。这不是可发布的通用模型；下一步固定实验边界，对缺口骨架做联合键长和键角修复，保持观测锚原子位置。
- 复算工件 artifacts/rna_pilot/gap_benchmarks/1rna_transfer_plus_157d_sensitivity.json，字段 gap_sensitivity_exact_anchors、gap_sensitivity_exact_anchor_qc。未重跑全库。

## 2026-11-19 续做：固定双锚的缺失残基刚体修复

- 增加 scripts/rna_pilot/probe_fixed_anchor_gap.py。固定实验锚坐标，仅优化缺失残基的六个刚体自由度；用 4U3L 局部键长/三个角度的中位数作参考，1RNA 遮蔽坐标只参与事后评分。0.50 Å 位移上限在候选验收时复核，另要求两个接头均满足旧诊断窗口、片段内近接触不增加及通过非目标链距离筛查。
- WSL dip2 重跑两个 1RNA 精确固定锚点候选。A 链窗口 12 通过有限诊断：低角从 86.63° 升至 97.51°，最大移动 0.450 Å，遮蔽残基 RMSD 0.391→0.236 Å（22 个重原子）。B 链窗口 26 虽然 RMSD 0.432→0.280 Å，低角仍为 88.58°，明确拒绝。候选本身来自 2 Å 探索性预筛，不是严格默认筛选的跨条目正例，也未验证扭转、糖手性、密度或全链环境。
- 工件 artifacts/rna_pilot/gap_benchmarks/1rna_transfer_plus_157d_sensitivity.json（rigid_gap_trials）。新增 Windows 专项 1 项通过：测试刚体内部距离保持、输入锚点不变及目标误差下降。未接入正式默认行为。后续应将允许的骨架自由度与候选去重、最终锚约束一并考虑，并在未用于开发的新条目验证。

## 2026-11-19 续做：固定锚点的磷酸自由度

- 在缺失残基六个刚体自由度外，增加 P/OP1/OP2 绕 O5′–C5′ 旋转，搜索上限 ±20°，保持磷酸组、轴上原子及糖环内部几何。两个 1RNA 候选使用原有的 0.50 Å 位移限值和接触筛查，分别与刚体结果比较；不改变默认接口。
- WSL dip2 实跑，两例均通过既有有限几何诊断。B 链低角从刚体方案的 88.58° 提高到 92.29°，磷酸转动 14.02°，最大重原子移动 0.350 Å，无新增片段近接触。对遮蔽真值的 RMSD：A 链刚体 0.236 Å、磷酸方案 0.358 Å；B 链刚体 0.280 Å、磷酸方案 0.423 Å。增加自由度改善了筛查，并未改善坐标准确度。工件字段 phosphate_gap_trials；Windows 两项专项检查通过。
- 这是开发集上的诊断阳性，不算严格补缺成功。下一步冻结候选优先级（刚体过筛优先），纳入周期扭转诊断，并在未用于开发的结构上检查通过率和真实原子 RMSD。

## 2026-11-19 续做：冻结候选选择并复测独立 438D

- 候选选择冻结为先用通过几何诊断的刚体方案，否则评估磷酸方案。报告四角联合周期偏差；遮蔽真值 RMSD 与扭转描述量不参加选择。1RNA 复跑：A 链选刚体（0.236 Å），B 链选磷酸（0.423 Å）。
- 新增公开实验坐标 [438D](https://www.rcsb.org/structure/438D)，SHA-256 d5f34520caed139d1b931be000b39a36ef2d8bc4a6616532aabb3cb8c9f6ef4c。14 窗中 4 窗有覆盖，4 个显式帧路径均被拒。B 链 13 CGC 是唯一严格补缺阳性：兼容入口 15 候选；启用精确坐标固定并保持原有 1 Å 锚初筛后，仍返回 13 个（有重复）。排序第一 RMSD 0.412 Å；全部候选 RMSD 0.277–0.620 Å（23 共同重原子）。其他覆盖窗口没有候选。
- 放宽筛选的局部修复也只在同一个窗口产生通过探针的候选，未扩大成功窗口数。当前证据支持一个跨条目固定锚点阳性；不能代表整条 RNA 路径或全序列泛化。工件 artifacts/rna_pilot/gap_benchmarks/438d_transfer_plus_157d_sensitivity.json。WSL dip2 端到端复跑与 3 项专项检查通过；下一步按最终缺失原子坐标去重并在明确来源隔离的更多窗口上验证。

## 2026-11-19 续做：RNA 缺失坐标去重与发布边界

- RNA 补缺接口新增可选缺失区坐标去重；原子库存和 0.001 Å 量化坐标共同形成指纹，保留几何同组的最佳排序候选，返回上限按去重后的数目判断。原始路径总数仍报告，默认行为不变。此方法基于网格，不是 RMSD 聚类。
- WSL 补缺专项 12 项通过，438D 严格精确锚点阳性从 13 条通过路径归并到 7 个缺失几何，首选仍为 0.412 Å。1RNA 严格面板仍无候选。已更新科研交接入口和 docs/guide/release-evidence.md，明确路径、缺口及化学边界。通用发布、打包后回归及扩大的独立验证仍未验收。

## 2026-11-19 续做：离线构建包与包外回归

- 将构建后端改为本机已有的 setuptools/wheel；明确将 RNA 注册 JSON、原子模板和模拟参数纳入包，排除本机生成的扩展二进制。没有安装依赖、推送或发布。
- 新增 scripts/gap_benchmarks/check_release_package.py。它在临时目录构建 sdist 与 wheel，从 wheel 解包位置隔离导入，运行真实模板构建和三份专项测试。首次包外专项失败是测试坐标未复制；补齐外部夹具并确认模块来自解包目录后 29 项通过（4.16 秒）。8 bp DNA 双链正常生成，16 残基、14 条预期连接，13 个注册 DNA 模板与 RNA 注册 JSON 均存在。
- 报告 artifacts/gap_benchmarks/release_package_check.json。该证据仅覆盖本机已有依赖和解包运行；未验证空白环境安装、Windows、轮子可重复字节、导出格式或新的科学验收。后续应独立推进这些验收及跨条目模型质量。

## 2026-11-19 续做：标准 DNA/RNA 装配片段的 mmCIF 导出

- 给两个片段装配对象加入 save_mmcif()，共享 Bio.PDB 写入器。冷读测试对照标准组件身份、RNA 坐标与完整连接边、DNA 的两个 O3′–P 连接。以装配对象作为连接来源，编号为生成片段 A/1 起；不保留原始作者编号或实验坐标附属属性。按 wwPDB PDBx 字典填写连接级别，芳香键级标为未知并保留边。此导出不是沉积系统验收。
- WSL 全库 184 项通过、2 条既有警告（在最后键级词汇修正前）。下一项优先从新 wheel 验证导出，再补充跨软件回读、整个双链输出及独立 RNA/DNA 科学验证。格式支持边界见 docs/guide/release-evidence.md。
- 按 wwPDB 字典修正不支持的芳香键级词后，WSL DNA/RNA 导出与装配专项 29 项通过、2 条既有警告。

## 2026-11-19 续做：标准 DNA 双链 mmCIF 与两种回读

- 新增 Nucleic.save_mmcif()，共享片段导出器，按链内编号为多个链分配 atom_site 和连接地址。同序列链共用实体；保留 MDTraj 模型给出的显式连接，不根据距离推断。适用标准 DA/DC/DG/DT，原始编号和实验附属属性不在范围内。
- WSL DNA/RNA 导出与装配专项 31 项通过、2 条既有警告。离线重建 wheel，隔离解包后 31 项通过（3.61 秒），报告 artifacts/gap_benchmarks/release_package_check.json。Gemmi 用独立 dip2 直接回读成功，核对两条链、全部原子和边，含 6 条 O3′–P。此前混用 Python 环境失败仅是运行器配置，最终未混用环境或安装依赖。
- 尚无 OneDep 验收，导出保真也不代表骨架几何正确。下一轮继续独立结构验证并改进标准 RNA 显式帧构建；保留当前格式检查作为发布回归。

## 2026-11-19 续做：RNA 双端帧拟合与提前装配检查

- 现有显式帧 API 新增可选 balance_frames；对模板作一次刚体调整分担两端姿态残差，以较差端判断帧限值。可选模式将相邻片段装配检查前移至路径搜索并仍复核最终装配。默认不变。
- WSL RNA 专项 36 项通过、2 条既有警告；dip2 实跑 1RNA、438D。1RNA 仍 0/24；438D 从 0/4 到 1/4，B 链 12 GCG 两条键长 1.624/1.632 Å、零近接触。最大帧平移残差 0.216 Å，旋转残差 1.944°。加入提前装配检查未再扩大成功数；该对照支持短片段实验功能，不支持整链发布。
- 两份逐窗报告字段 balanced_path。下一步扩充独立模板来源及目标窗口，并检查糖环立体化学和完整目标环境；已验证窗口可作为正对照。

## 2026-11-19 续做：RNA 片段放回结构的几何复核

- 新增糖环四个手性中心的有向体积符号检查，并用经哈希核对的 4U3L 同一原子顺序作为参考。环境从 438D 沉积的不对称单元中移除目标三残基后建立，覆盖同链其余部分、对链及其他已建模重原子；预期两条跨界共价对从近接触计数剔除，但距离另报。不包含晶体对称邻居。
- WSL 复算 438D B12–14 的 GCG。12/12 个糖环中心的符号与参考一致；在 2 Å 筛查下没有片段内或外部非键合近接触。两端接回原链的距离为 1.864 Å 和 1.761 Å，高于片段内部连接 1.624/1.632 Å；接口需要单独验收，尤其不能把手性正确当成糖环构象或完整模型已验证。
- 两项专项检查通过；逐项证据见 artifacts/rna_pilot/gap_benchmarks/438d_transfer_plus_157d_sensitivity.json 的 balanced_path.context。下一步针对两端接回偏差做约束测试，并扩充独立目标面板。

## 2026-11-19 续做：RNA 片段两端的刚体约束对照

- 在 438D B12–14 GCG 片段上保持周围原子固定，只允许整段做刚体变换；最大位移限 0.35 Å，两个 O3′–P 靶值均为 4U3L 参考中位数 1.603 Å。验收要求两端误差均不增加且落在 ±0.10 Å 内，不新增 2 Å 近接触。
- WSL 实跑：两端键长 1.864/1.761 Å → 1.608/1.603 Å，最远移动 0.315 Å，片段内部几何保持，无新增近接触。复算最终键角和扭转：三个键角均未越过现有宽松窗口，首端 C3′–O3′–P 由 110.8° 降至 107.4°，不是每项都改善。尚未核验调整后的目标帧容差或晶体对称邻居，未输出为正式结果。
- 工件 artifacts/rna_pilot/gap_benchmarks/438d_transfer_plus_157d_sensitivity.json，字段 balanced_path.context.boundary_rigid_trial。3 项专项测试通过。下一步复验调整后的目标帧偏差，并在额外独立窗口上检验同一预算，不用留出真值调参。

## 2026-11-19 续做：RNA 边界试验的最终帧检查

- 用移动后原子重新提取全部三个碱基帧，与实验目标逐一比较。438D B12–14 的坐标最大平移/旋转残差从 0.216 Å / 1.944° 变为 0.346 Å / 3.301°，仍在同一 0.50 Å / 6° 容差内。
- 另在求解过程中同时约束每个帧及每个原子的位移，结果与只约束原子位移的方案近同，两端为 1.608/1.603 Å，最大原子移动 0.315 Å，零新增近接触。两方案均通过帧与距离联合诊断。该结果仍只是一份开发过程中已反复使用的 RNA 片段；未改变正式接口。
- WSL 438D 对照复算成功，Windows 专项 4 项通过（包括紧帧预算试例）。结果在 artifacts/rna_pilot/gap_benchmarks/438d_transfer_plus_157d_sensitivity.json 的 balanced_path.context。下一步扩大独立目标面板，冻结 0.35 Å 原子移动、0.50 Å/6° 帧容差和 ±0.10 Å 接口距离窗口，再评价跨条目通过率。

## 2026-11-19 续做：冻结预算的 2G3S 留出对照

- 加入 RCSB [2G3S](https://www.rcsb.org/structure/2G3S) 的标准合成 RNA 八聚体坐标。目标文件 SHA-256 2a1f6581845932f726c47ed18b1258f28918a9237f256bbc7ecd35530785be7f；库仍使用离子系列加 157D，原有容差不改。报告现分开计算总窗、覆盖窗、严格补缺、双端帧装配和联合边界通过数。
- 10 条链是同一条目的晶体拷贝：60 个窗口中 20 个覆盖，4 个 CGU 窗口在原 1 Å 锚初筛加精确固定坐标下返回候选，去重后分别 3、3、3、1 个。首选遮蔽重原子 RMSD 为 0.360–1.258 Å（各 23 个原子）；4 个首选无片段内 2 Å 近接触。其中 F311 的接头键角为 151.8° 与 84.8°，未通过现有宽松角度窗口；因此原接口返回数不能当作最终几何通过数。
- 20 个覆盖窗口均无显式帧装配，故没有可执行联合边界修复的候选。该结果说明补缺模式在另一个条目有几何正例，但当前帧装配并未迁移。WSL dip2 实跑；未改正式 API、未运行全量测试。工件 artifacts/rna_pilot/gap_benchmarks/2g3s_transfer_plus_157d_sensitivity.json。下一步优先把最终连接角筛选接入可选的精确锚点输出，再对显式帧候选进行误差分解。

## 2026-11-19 续做：精确固定锚点后的连接角筛查

- RNA 补缺接口新增可选 anchor_angle_windows_deg。在写入精确锚坐标、复核连接键长后，对两端三个可选角度逐一应用区间；超差、退化和缺失均计入 pinned_anchor_angles，不进入排序去重。默认行为不变。
- WSL 14 项补缺专项通过，2 条既有警告。2G3S 的 4 个原有精确固定阳性中，B111/C203/D211 分别保留 2/1/3 个去重候选，F311 无候选；共 3/20 覆盖窗通过此新增筛查。438D 的 B13 正对照保持 7 个去重候选，首选 RMSD 0.412 Å。两份报告包含原模式与新增模式。独立条目的手性、扭转和完整环境仍需核查；下一步首先增加显式帧失败的量化诊断并寻求不同片段来源和可控形变。

## 2026-11-19 续做：显式帧路径的逐步诊断

- 新增可选 diagnostics 字典：记录模板覆盖、逐步平移/旋转单项或共同超限、最近模板残差、拼接连续性拒绝与装配拒绝数。仅报告实际访问的步骤，不改变候选、阈值或排序。补缺和片段专项 38 项通过，两条既有警告。
- WSL dip2 复跑三个条目。1RNA 的 24 个覆盖窗：6 个卡在帧、18 个卡在拼接；2G3S 的 20 个覆盖窗：9 个帧、11 个拼接；438D 的 4 个覆盖窗：1 个帧、2 个拼接、1 个通过。拼接搜索中，1RNA 有 101 次连续性和 71 次装配拒绝，2G3S 有 90/88 次，438D 有 64/74 次（含成功窗的搜索组合）。这些是候选组合计数，不是独立窗口数。
- 报告字段 balanced_path_diagnostics。后续优先在保持帧、糖环及键几何约束下，测试共享残基协调或不同片段来源；单独松动帧阈值不能解决多数已有帧可行路径的拼接问题。

## 2026-11-19 续做：共享残基刚体协调

- 在三残基窗口中，将共享残基的一套完整坐标刚体拟合到两个副本的中点，保留其内部原子距离。装配新增可选 shared_coordinates，仅允许替换共享残基，复核相对两份源坐标的位移及每个原始键长；默认装配不变。探针还复核最终三个帧与片段内近接触。
- WSL 实跑，原先失败的窗口中 1RNA 新增 1/24，2G3S 新增 3/20，438D 三个失败窗无新增（原一个阳性保留）。新候选均满足 0.50 Å / 6° 帧限制，最大共享原子位移 0.303–0.480 Å，最大键长变化 0.033–0.098 Å，无片段内 2 Å 近接触，现有三个宽松连接角均过筛。未检查这些候选接回完整结构时的边界、晶体邻居或更长路径，不能用于整链支持声明。
- WSL 专项 39 项通过、2 条旧警告。逐窗结果字段 shared_residue_rigid_probe。下一步把新通过的四个窗口接回完整结构复核；若通过，再验证长于三个残基时多个重叠界面能否一致求解。

## 2026-11-19 续做：新增共享协调片段接回原结构

- 将共享残基刚体试验的首选片段接回沉积不对称单元，对实际存在的一端或两端分别核对键长、三个键角、最终帧和外部近接触。不对链端虚构第二个连接。使用原 0.35 Å 原子位移、0.50 Å / 6° 帧限制与 1.603 Å ±0.10 Å 接口距离诊断。片段内几何和手性由刚体变换保持。
- 2G3S 新增的 B111 CGU、D210 GCG、D211 CGU 三窗全部通过联合诊断，六个接口最终长 1.599–1.608 Å，零外部 2 Å 近接触。原 438D 阳性仍通过。1RNA A12 UAA 位于链末，只需检查一个接口；距离从 2.016 到 1.676 Å、帧仍合格，但 O3′–P–O5′ 仅 83.03°，未通过。没有自动导出为正式模型。
- WSL 复算三份留出报告，无新全库测试；字段 shared_residue_rigid_probe.best.context。下一步检查四残基及更长路径的多个共享界面，并验证片段来源和最终几何约束是否仍能同时满足。

## 2026-11-19 续做：四至六残基共享界面压力测试

- 共享残基探针扩展到多段路径，缓存各相邻套件的刚体协调结果，尝试同一条路径上的所有共享坐标，最终统一检查来源键长、帧位置/方向与近接触。报告有覆盖而未到整段、已装配及被上限截断三类结果。单次运行切换使用左或右来源的完整共享残基作为刚体起点，两种策略均不修改阈值。
- WSL dip2 复跑：1RNA 60/60 窗口覆盖，2G3S 10/120，438D 2/30；按长度汇总，共覆盖 34 个四残基、20 个五残基、18 个六残基窗口。各有 26 条路径在两种刚体起点下进入最终装配，全部在 O3′–P 键长变化超过 0.10 Å 时被拒绝；没有因路径上限截断，六残基窗口没有进入最终装配。1RNA 和 438D 缺口以及短片段的原对照保留，不从长片段零结果推导普遍无解。
- 文件为 artifacts/rna_pilot/gap_benchmarks/*_transfer_plus_157d_long_paths.json。复跑：conda run -n dip2 python -B scripts/rna_pilot/evaluate_1rna_transfer.py --entry 1RNA --supplement 157D --long-paths-only（另换 438D、2G3S）。下一步对整段共享残基姿态联合求解，以所有源 O3′–P 界面为约束，同时保持帧、手性、位移和接触验收；不以放宽 0.10 Å 为解。

## 2026-11-19 续做：多个共享残基联合刚体求解

- 对此前可进入最终装配的路径，联合优化每个共享残基的刚体姿态。约束每个原子相对两份源坐标的 0.50 Å 位移，以及每条源跨残基键的 0.10 Å 长度变化；成品重新检查全部来源键、所有帧和近接触，再放回实验不对称单元。
- WSL dip2 三份长路径对照复算：独立协调 0/72；联合求解有 5 个窗口通过片段级筛查，其中 4 个四残基、1 个五残基。1RNA B20 UAUA、2G3S B110/D210 GCGU 三个四残基窗通过上下文诊断；其他两个片段未通过接回检查，六残基仍无阳性。通过的三个片段内部连接角也在现有宽松窗口内。未改变阈值或默认接口。
- 工件 artifacts/rna_pilot/gap_benchmarks/*_transfer_plus_157d_long_paths.json，字段 joint_probe、joint_assembled、joint_context_passed。代码语法与 diff 检查通过，未重跑全库。下一步将目标帧纳入多界面联合求解本身，扩展来源覆盖并用新增独立实验目标检验，不以现有窗口调阈值。

## 2026-11-19 续做：将逐帧容差纳入联合求解

- 保留上一轮联合求解作对照；新增 joint_frame_probe，把每个共享残基相对目标帧的 0.50 Å 与 6° 限值写入优化器，装配后仍从原子重新提帧复核。末端残基在此阶段固定，接回原结构仍单独检查。
- WSL dip2 重跑 1RNA、438D、2G3S，共 72 个覆盖窗。两种联合求解的窗口结果相同：5 个通过片段级，3 个四残基通过上下文联合检查，五残基仍无上下文阳性，六残基无候选。2G3S B110 的旋转约束实际达到 5.999999°，说明约束影响选出的姿态；该窗接回的两条边为 1.654/1.640 Å，仍在原窗口。未提升通过数。
- 1RNA 五残基首端在现有边界调整后仍为 1.183 Å，并有一处近接触，是下一步应优先处理的案例。438D 四残基的次端为 1.797 Å，未过界面距离。后续将外部边界和内部共享残基姿态纳入同一次优化，并把冻结流程应用于独立条目；不放宽验收窗。
- 结果保存于 artifacts/rna_pilot/gap_benchmarks/*_transfer_plus_157d_long_paths.json。脚本语法和 diff 检查通过，未重跑全量测试。

## 2026-11-19 续做：内部共享姿态与外部接口一次求解

- 长路径对照新增 joint_boundary_probe。将各共享残基姿态及整个片段的刚体姿态共同优化；约束内部来源键长、相对两份源坐标的位移、整体移动、逐残基目标帧和原链接口距离。周围原子固定，最终直接检查手性、界面键长/键角及近接触，不把二次调整计入该方案通过数。
- 三组 WSL 复跑，共 72 个覆盖窗。1RNA B20 UAUA 和 2G3S B110/D210 GCGU 三个四残基窗直接通过；外部接口分别约 1.603/1.603、1.642/1.630、1.603/1.603 Å，均无低于 2 Å 外部非键合近接触。五残基未找到满足这一组约束的解；六残基仍无候选。不能解释为普遍无解。
- 此方法省去这三个窗口的二次整体调整，未增加通过窗口数。比较结果分别见三个 *_transfer_plus_157d_long_paths.json。未改默认接口、未跑全库。下一步用冻结限值引入额外独立合成 RNA 条目，并报告覆盖不足与全约束不可达两类结果。

## 2026-11-19 续做：8FEP 留出条目的逐阶段诊断

- 使用 [RCSB PDB 8FEP](https://www.rcsb.org/structure/8FEP) 官方坐标，`artifacts/rna_pilot/reference/8fep.cif` 的 SHA-256 为 `9c6d271218c15f03d8b75ae30240243259543a54e2a9cd3e16f3518b4b764517`。8FEP 只提供目标帧与结构环境。沿用离子系列和 157D 的模板、0.50 Å / 6° 帧容差及其他冻结限值。
- 四、五、六残基窗口的模板覆盖分别为 6/13、5/12、4/11。共 21/36 窗缺 CU 或 UC，其余 15 窗均至少有一步缺少满足帧容差的模板。基线和联合求解的完整路径评价均为零，无搜索截断。此次数据仅能定位到模板覆盖或帧匹配，无法评价装配及外部接口优化。
- WSL dip2 执行 `conda run -n dip2 python -B scripts/rna_pilot/evaluate_1rna_transfer.py --entry 8FEP --supplement 157D --long-paths-only`，保存于 `artifacts/rna_pilot/gap_benchmarks/8fep_transfer_plus_157d_long_paths.json`。后续固定此报告作基线，从其他条目补齐上下文与构象覆盖，再用新留出条目检验；当前无需扩大计算资源。

## 2026-11-19 续做：补齐 8FEP 序列模板并定位帧超差

- 8FEP 基线保留。用已存的 [438D](https://www.rcsb.org/structure/438D) 作为额外模板来源，提取 12 个连续标准 RNA 内部套件。CLI 支持重复传入 `--supplement`，按来源保存坐标哈希和套件数，检查目标及重复来源隔离。单来源输出兼容原字段。
- WSL dip2 运行 `conda run -n dip2 python -B scripts/rna_pilot/evaluate_1rna_transfer.py --entry 8FEP --supplement 157D --supplement 438D --long-paths-only`，退出码 0。报告 `artifacts/rna_pilot/gap_benchmarks/8fep_transfer_plus_157d_plus_438d_long_paths.json` 的来源哈希及与基线相同的阈值均已核对。模板覆盖从 15/36 增至 36/36，各窗口仍至少有一步超 0.50 Å 或 6°，完整路径评价为零。
- 新增 `frame_misses` 逐步报告，用同一个套件的两个残差确定近失。按链和残基去重，七个超差步的最近模板中，两步仅位移超差、一步仅旋转超差、四步两者均超差。CU 出现三次；最差位移为 UU 的 1.148 Å，最大旋转为 CU 的 9.13°。后续优先扩大这类有向步的构象覆盖，并冻结扩充后的库，在另一个目标条目复查。当前增量属基准层，未重跑全库，尚无新装配阳性。

## 2026-11-19 续做：增加 255D 构象并用 420D 留出复查

- 现有 2G3S 内部相邻对仅包含 CG、GC、GU、UG，与 8FEP 的七个超差步无重合。改用 [255D](https://www.rcsb.org/structure/255D) 的 2.00 Å X 射线坐标，提取九个标准内部套件，含 CU、UU、UC。新目标 [420D](https://www.rcsb.org/structure/420D) 为 1.90 Å X 射线结构，含两条标准 RNA 链。两个坐标来源的 SHA-256 均与报告实查一致；420D 只提供目标帧和结构环境。
- 阈值冻结为 0.50 Å / 6° 等原限值。8FEP 超差步从七个降为六个，链 AAA 的 15–16 CU 通过帧筛查。9–10 UC 近失从 0.948 Å / 7.30° 改善为 0.619 Å / 3.67°，位移仍超限。36 个窗口仍都缺至少一个合格帧候选。
- 420D 原库与扩充库均覆盖 48/72 窗，余下 24 窗缺 CA 或 UG。唯一所有相邻步均有合格帧候选的窗口为 B 链 26 开始的 AAUC，其共享残基重叠 RMSD 超限。两组均未进入完整装配。420D 链 A 的 12–13 UC 近失改善至 0.208 Å / 6.32°，未过旋转筛查。候选增加没有扩大窗口级通过率。
- WSL dip2 三次运行退出码均为 0。复算使用 `evaluate_1rna_transfer.py --entry 8FEP --supplement 157D --supplement 438D --supplement 255D --long-paths-only`，另用 `--entry 420D` 比较有无 `--supplement 255D`。三份新增结果在 `artifacts/rna_pilot/gap_benchmarks/`，使用各条目小写开头。未重跑全库测试。下一步先量化 AAUC 共享残基的超差来自碱基、糖还是磷酸，并验证是否存在保留每个界面几何的可行拼接，同时继续补足 CA/UG 和非典型配对环境下的构象覆盖。

## 2026-11-19 续做：420D 共享残基的位移下界与联合求解

- 420D B26–29 AAUC 的首个共享残基为 B27 A。157D 的两个模板放置后全重原子 RMSD 为 0.701 Å；分组 RMSD 分别是碱基 0.745 Å、糖 0.587 Å、磷酸 0.851 Å。碱基 N6 是最远的对应点，间距 0.967 Å。因此任何单一坐标至少要离其中一份源坐标 0.483 Å，接近每原子 0.50 Å 的预算。
- 并列试验用最大对应原子间距的一半作联合求解的预筛，替换该试验的源间 RMSD 预筛和初始刚体位移预筛。原基线保留。最终求解仍执行两份源坐标的逐原子移动预算、来源键长变化、目标帧和外部接口约束，之后执行相同的原子几何复核。
- 原基线进入完整求解 0 条；两种刚体起点各有 1 条进入联合求解，均未找到满足约束的坐标，也均无搜索截断。有限优化失败无法判定构象普遍不可行。WSL dip2 复跑退出码 0，报告为 `artifacts/rna_pilot/gap_benchmarks/420d_transfer_plus_157d_plus_438d_plus_255d_long_paths.json`。仅改基准脚本，未重跑全库。后续可逐组求解以定位紧约束，再决定应增加哪类模板和骨架自由度。

## 2026-11-19 续做：依次加入位移、内部键长、帧和外部接口约束

- 联合求解探针新增逐组可行性记录。前三组固定片段的整体姿态，逐步加入源原子位移、内部键长和目标帧；第四组加入外部接口键长及整体位移预算。每组记录优化器状态和独立量测的最小余量，以可行解作为后续起点。最终验收仍使用原来的全约束。
- WSL dip2 复跑 420D B26–29。两种刚体起点均能满足 0.50 Å 原子位移。左来源起点加内部键长后未求得可行解。右来源起点同时满足位移、内部键长和目标帧，最差内部键长变化 0.0269 Å，最大帧偏差约 0.477 Å / 5.85°；加入外部接口和整体位移预算后仍无可行解。后者是本次搜索中首个未满足的约束组，尚未拆分到具体链端。
- 复算报告字段 `joint_constraint_traces`。下一步在右来源的可行内部构象上，分别追加上游和下游接口，量测每个接口的可达范围，再决定是否给末端增加独立的姿态自由度。
- WSL Conda base 全库回归 `python -B -m pytest -q -p no:cacheprovider` 为 194 passed、2 条既有 PyLk Cython 回退警告。420D 约束试验由 dip2 单独执行，退出码 0。

## 2026-11-19 续做：分别检验 420D 的两个外部接口

- 对满足内部约束的右来源 AAUC 构象，新增单端诊断。先根据距离的三角不等式计算到键长允许区间的最小原子位移，再在保留内部、帧和整体位移约束下对可达端做单独优化。双端复核仍使用原验收条件。
- 上游 P 接口初始为 2.167 Å，进入 1.603 Å ± 0.10 Å 区间至少需移动 0.464 Å，超过整体位移预算 0.350 Å。只要该端的局部坐标固定，当前模型中的任何整体刚体运动都无法闭合上游接口。
- 下游 O3′ 接口初始为 2.029 Å，位移下界为 0.326 Å。单端求解实测降到 1.679 Å，满足当前键长约束，同时上游仍为 2.037 Å。该诊断未对单端结果进行键角或外部近接触验收。双端仍无通过。下一步应在上游磷酸增加局部自由度，联合检查其内部键、外部连接角和近接触。
- WSL dip2 复跑 420D 退出码 0，结果在同一复算报告的 `joint_constraint_traces` → `external_geometry` → `endpoints`。本轮修改基准探针，未重跑全库。

## 2026-11-19 续做：上游磷酸的有界局部转动

- 对 420D B26–29 AAUC 增加对照 `upstream_phosphate_probe`。P/OP1/OP2 绕固定 O5′–C5′ 轴刚体转动，保留磷酸组内部几何、P–O5′ 距离和 P–O5′–C5′ 键角。片段整体移动维持 0.35 Å 预算，磷酸另有独立的 0.35 Å 局部移动预算。20° 转角上限在该几何下由原子位移预算收紧到 7.938°。
- WSL dip2 复算五个旋转起点，均收敛到该方向的转角边界，均未求得满足全部约束的坐标。一组将两端键长压到 1.703338 / 1.703297 Å，距允许上界仍约 0.0001 / 0.00006 Å，同时整体位移约超 0.037 Å、帧平移约超 0.027 Å。因此未输出候选，未进行输出候选的键角、手性或近接触验收。
- 报告保留预筛、单端和局部转动的并列结果，包括每次起点、最终转角和各约束余量。复跑命令沿用 420D 三补充来源；退出码 0。未重跑全库。下一轮检验能否在不扩大原子预算的前提下增加局部骨架自由度，例如将磷酸和相邻末端糖外侧键的扭转联合求解。

## 2026-11-19 续做：双扭转恢复两端键长，定位下游键角

- 420D B26–29 AAUC 的新试验在 O5′–C5′ 轴之外增加 C5′–C4′ 轴。第二个转动同时移动 O5′ 和磷酸组，保持链内共价键长；四个移动原子共同遵守原逐原子 0.35 Å 局部位移预算，片段整体仍为 0.35 Å。
- `upstream_backbone_probe` 在两轴约 +6.24° / −3.89° 时取得两端 O3′–P 长 1.683 / 1.703 Å，帧与内部键长通过，糖环手性一致，无片段内或外部低于 2 Å 的非键合重原子近接触。独立检查把成品拒绝在下游 O3′–P–O5′ 角 87.28°，低于 90° 阈值。
- `upstream_backbone_angle_probe` 把同一 90°–130° 窗口加入联合约束，从七个起点求解均无全约束候选。首个试算的下游键角接近 90°，但源原子位移仍超约 0.030 Å。后续应检验下游 O3′ 的局部自由度，保留当前双扭转及角度约束作对照。
- WSL dip2 两轮 420D 三来源对照均退出 0；末轮有两条既有 PyLk 警告和一条 SLSQP 试步裁剪到边界的警告。报告保存每个起点与最终筛查。本轮未重跑全库。

## 2026-11-19 续做：420D AAUC 双端局部调整通过现有筛查

- 保留上游两轴，新增下游 O3′ 绕固定 C3′–C4′ 轴的有界转动。调整只移动该 O3′，其局部位移与其他局部原子一样按 0.35 Å 限制，片段整体仍限制在 0.35 Å。联合约束包括下游 O3′–P–O5′ 键角。
- 420D B26–29 AAUC 在下游转动约 +14.96° 时通过现有检查。两端 O3′–P 距离分别为 1.6263 / 1.6125 Å，下游 O3′–P–O5′ 角 93.61°。内外接口角、糖环手性和 2 Å 重原子近接触筛查通过，最大帧偏差接近 0.50 Å / 6° 门限。终端运动前后重算所有 93 条片段共价键，最大长度变化约 4×10⁻¹⁵ Å。
- 结果保存在 `terminal_backbone_angle_probe.best.candidate_geometry`，含 84 个重原子及 93 条键。用 Windows Gemmi 重读 420D 链 B 的固定邻居，并从 JSON 坐标独立复算两端键长，一致。没有替换沉积结构。此窗曾用于开发，后续须将相同条件冻结后复查新条目或新窗口。未检查晶体对称邻居、密度和能量，未重跑全库。

## 2026-11-19 续做：冻结末端调整后验证 4JRT 和 1MIS

- 新增 [4JRT](https://www.rcsb.org/structure/4JRT) 的 2.60 Å X 射线 RNA 双链，以及 [1MIS](https://www.rcsb.org/structure/1MIS) 的最小化溶液 NMR 平均 RNA 双链。两条目均仅作目标，各用两个标准 RNA 链的所有四至六残基窗。源 CIF 和报告哈希一致，合并模板清单与 420D 一致。冻结的探针 SHA-256 为 `81e955dcb3b37eb4450a6a805fdd9b20c7e6d3f9a73c97f27e030a183cd4f2c3`，评估脚本只新增条目入口和末端方案的窗口、路径及上下文通过计数。
- 4JRT 共 48 窗，4 窗有模板，其余缺 UG、CA 或 CC。3 个覆盖窗未通过逐步帧筛查。A8–11 GCGG 进入新方案的完整求解，基线无路径进入求解。7 个末端起点均未通过；分组诊断在加入外部约束之前就未找到满足 0.50 Å 共享原子位移的刚体解。未发现搜索截断。
- 1MIS 共 24 窗且全部有序列模板，每窗至少一步超过帧限值，两种方案均未进入完整求解。该结果适用于所用 NMR 平均坐标，未检验 NMR 构象系综。两条目均无新的上下文通过窗口。
- WSL dip2 执行 `evaluate_1rna_transfer.py --entry 4JRT --supplement 157D --supplement 438D --supplement 255D --long-paths-only`，另设 `--entry 1MIS`。两次均退出 0。结果为 `artifacts/rna_pilot/gap_benchmarks/{4jrt,1mis}_transfer_plus_157d_plus_438d_plus_255d_long_paths.json`。未重跑全库。下一步应补足 UG、CA、CC 和构象多样性，并对有完整帧候选的窗口扩大双端验证面板。

## 2026-11-19 续做：为 4JRT 补齐序列模板

- 新允许从 [420D](https://www.rcsb.org/structure/420D) 和 [1RXB](https://www.rcsb.org/structure/1RXB) 提取标准内部套件。420D 的连续坐标提供 CA 和 UG；1RXB 的 1.80 Å X 射线 RNA 双链提供内部 CC。1RXB 坐标 SHA-256 为 `3f671bcb5fb4ac42e52e0876bc29cd24dc8c829da5e96cb9a982f55af698d17d`。4JRT 只作目标，冻结探针和阈值。
- 以原 4JRT 三补充模板为基线，分别追加 `--supplement 420D` 和 `--supplement 420D --supplement 1RXB`。序列预检对应 4/48、39/48、48/48 窗有全部所需二核苷酸模板。原基线报告保留。WSL 完整几何对照仍在执行，预检只判断序列模板覆盖。
- WSL Conda base 全库回归为 194 passed、2 条既有 PyLk 警告，执行时间 39.34 秒。该结果是软件测试，几何通过数以 4JRT 工件为准。
- 两组 WSL dip2 进程已实查占用 CPU：追加 420D 的 PID 1761，运行 08:00、CPU 07:58；追加 420D 和 1RXB 的 PID 2260，运行 06:55、CPU 06:54。Codex 运行句柄分别为 97184 和 12633。继续时先轮询原进程并检查同名报告，避免因暂时没有输出而重复运行。
- 后续长路径调用可用 `conda run --no-capture-output -n dip2` 与 `--long-paths-only --progress`，每完成一个窗口即在 stderr 写条目、链、起始残基和进入末端求解的路径数。已用 1MIS 验证 24 条逐窗消息和正常退出。

## 2026-11-19 续做：4JRT 分阶段预检与搜索规模

- 评估脚本新增独立的 `--frame-preflight`，与完整模式共用帧筛查代码。逐窗报告模板覆盖、帧候选、重叠前组合数，以及按原 RMSD 或原原子位移下界筛过所有相邻接口的路径数。两种重叠路径计数各自独立，后面仍有刚体协调及完整几何求解。预检文件不覆盖完整运行文件。
- WSL dip2 三套库实跑通过。覆盖窗口从 4 → 39 → 48，全步满足帧限值的窗口从 1 → 12 → 16，帧筛后组合数从 15 → 1011 → 4490；再经共享原子位移下界，可能路径为 1 → 62 → 299。末库覆盖全部 16 种二核苷酸，299 条中有 40 条属于同一个六残基窗口。以上是求解前路径计数，不计为模型或几何成功。
- 工件见 `artifacts/rna_pilot/gap_benchmarks/4jrt*_frame_preflight.json`。基准库复核逐窗帧候选和近失与既有完整 4JRT 报告完全一致。两组上一轮启动的完整 WSL 作业沿用启动时的冻结代码和参数，继续等待原工件。
- 最新 WSL 实查：PID 1761 运行 12:03、CPU 12:01；PID 2260 运行 10:58、CPU 10:57。两个进程均为运行态，未生成完整报告。句柄保持 97184 和 12633。

## 2026-11-19 续做：长路径基准支持单窗口独立复算

- 新增 `--window CHAIN START LENGTH`，按作者链和残基编号选择四至六残基窗口，使用与全量相同的模板、筛查和求解。独立写带窗口后缀的 JSON，按窗口统计只汇总选中项，不覆盖全量报告。
- WSL dip2 复算 420D `--window B 26 4`，退出 0。与原全量报告中的 AAUC 逐字段相同，包括候选坐标、键图、手性、界面角和求解轨迹。工件为 `artifacts/rna_pilot/gap_benchmarks/420d_transfer_plus_157d_plus_438d_plus_255d_long_paths_B_26_4.json`。
- 追加 420D 的 4JRT 库中，A7–11 UGCGG 是唯一通过原子位移下界预筛的五残基窗口，共一条路径。用相同库启动 `--window A 7 5 --progress` 的独立计算，两组 4JRT 全量对照继续沿用原句柄。
- UGCGG 单窗运行退出 0。基线没有路径进入完整求解，末端三扭转模式有一条路径，九个起点均未通过。逐组试验从共享原子位移阶段就未找到可行姿态，不能将失败归因于末端几何。报告 `artifacts/rna_pilot/gap_benchmarks/4jrt_transfer_plus_157d_plus_438d_plus_255d_plus_420d_long_paths_A_7_5.json`。此为追加 420D 库的单窗证据；全量结果仍待两组原工件。

## 2026-11-19 续做：验证并上传 GitHub fork 开发快照

- 按用户授权把源码、测试、公开基准资料和说明提交至 [Milucoloryn/mdna 的 codex/mdna-structure-modeling 分支](https://github.com/Milucoloryn/mdna/tree/codex/mdna-structure-modeling)。远端已核对为 `afc749496f5eee08c9bf1d7eb3cd1428a37a9c87`，fork 主分支仍为 `8fa36bfd9876c23ac76372b2a5b3a7900cc40579`。本机状态文档、环境清单和第三方下载缓存保留在本地。
- 从最终提交的 Git 归档解包运行 WSL 全库测试，194 项通过、4 条既有警告。离线构建 sdist 和 wheel 成功，解包 wheel 专项回归 35 项通过。第一次干净快照出现 3 个 PDB 来源哈希失败，通过 `.gitattributes` 保留依赖哈希的坐标原始字节后复算通过。
- 上传的是开发快照。尚在运行的扩充模板 4JRT 全量作业、420D 的晶体对称近接触复核以及通用建模发布验收仍在后续范围。

## 2026-11-19 续做：4JRT 部分扩库全量结果与 420D 晶体接触

- 仅追加 420D 的 4JRT 全量作业（句柄 97184）退出 0。39/48 个窗口有序列覆盖，62 条路径进入末端联合求解，最终 0 窗通过。两个四残基片段越过求解器筛查后被独立检查拒绝：A7 UGCG 的上游连接角为 154.30° 和 80.54°，B16 GCAC 有一对外部重原子近接触。五及六残基无通过。完整报告为 `artifacts/rna_pilot/gap_benchmarks/4jrt_transfer_plus_157d_plus_438d_plus_255d_plus_420d_long_paths.json`。加入 1RXB 的另一个全量作业继续按原句柄 12633 跟踪。
- 新增 `scripts/rna_pilot/audit_crystal_contacts.py`，用保留的 420D B26–29 AAUC 坐标在内存替换原窗口，再枚举空间群操作与晶格平移；仅排除中心不对称单元。沉积参考和重建结构中窗口对晶体对称邻居的 2 Å 重原子近接触均为零。以 4 Å 作诊断时均观测到对称接触，最近距离从参考 2.576 Å 降至重建 2.213 Å。另用合成 P1 周期边界验证跨晶胞接触计数。
- 对称复核为固定距离检查，未评估能量、密度和实验精度。工件 `artifacts/rna_pilot/gap_benchmarks/420d_B26_29_crystal_contacts.json` 记录输入哈希与 84 个窗口重原子。未重跑全库，本轮新结果保留本地。

## 2026-11-19 续做：4JRT GCAC 的磷酸间距约束

- 4JRT B16 GCAC 的外部近接触实际是新接入磷酸的 OP2 与 B15 O3′，两原子经新形成的 P–O3′ 键构成 1–3 关系。重建间距 1.623 Å，沉积坐标为 2.519 Å；按源 P–OP2 与重建 P–O3′ 距离换算，重建 O3′–P–OP2 约 62.9°。问题定位为上游磷酸局部几何。
- 新增限定窗口的 `--suite-path`，锁定 `438D:B:12-13 420D:A:2-3 4U47:A:5-6`，原模式精确重放了 1.623 Å 结果。并列探针在原预算下加入 OP1、OP2 至上游 O3′ 各至少 2.0 Å 的约束。从九个起点求解均未通过；其中一次达到约 2.000 Å，但源原子及整体位移仍超限约 0.132 / 0.230 Å。该约束试验没有放松最终筛查，也未修改默认完整面板。
- WSL 运行退出 0。报告 `artifacts/rna_pilot/gap_benchmarks/4jrt_transfer_plus_157d_plus_438d_plus_255d_plus_420d_long_paths_B_16_4_replay_9f27312666d9.json`。追加 1RXB 的原全量句柄 12633 仍可轮询，未重启。本轮未重跑全库。

## 2026-11-19 续做：复用同一窗口的套件帧筛查

- 长路径评估每个窗口只计算一次套件放置及帧候选，各求解变体复用这份输入。不同变体仍独立执行重叠、联合优化和几何验收。按实际评估分支，420D AAUC 的帧筛查调用从 11 次降至 1 次，4JRT GCAC 单路径重放从 12 次降至 1 次。
- WSL 复跑两个窗口均退出 0，两个 JSON 与改动前逐字节一致，含通过的 420D 坐标和被拒的 4JRT 路径。未重跑全库，未测量全量耗时变化。1RXB 完整对照 PID 2260 于实查时已用 CPU 33:25，随后原句柄仍在运行；没有重启作业。

## 2026-11-19 续做：直接对比上游与已上传 fork 提交

- 新增 `scripts/gap_benchmarks/compare_open_path_revisions.py`。从 Git 归档分别在独立 Python 进程导入上游基线 `8fa36bf` 与 fork 快照 `afc7494`，使用同一 48 bp 序列、种子 20261119、控制点及原子 QC。两提交在直线与原始急弯的旧调用上原子身份、顺序、坐标、帧位置及 QC 逐项相同。
- fork 显式启用 0.90 nm 输入路径偏差预算的平滑时，最大帧间转角为 98.619° → 45.166°，重原子近接触为 183 → 23，超出距离窗的 O3′–P 为 70/94 → 67/94。最终帧末端相对上游原始急弯移动 1.497 nm，超过输入路径预算；该值包含生成器按序列长度重新缩放路径的影响。
- WSL 运行退出 0，核对了两份旧调用的报告完全一致。积极结果针对显式平滑选项和该固定输入；仍无原子几何整体验收。本轮未重跑全库，新脚本与 `artifacts/gap_benchmarks/open_path_revision_comparison.json` 保留本地。

## 2026-11-20 续做：固定 DNA 路径端点并收回 4JRT 全量结果

- `mdna.make(..., preserve_path_endpoints=True)` 在显式开放路径上按原尺度布置指定数量的帧。可用 `max_step_deviation_nm` 拒绝与 0.34 nm 名义步距不相容的路径和序列组合。既有默认调用继续按序列重缩放。
- 固定种子 48 bp 急弯的两端误差均为零。固定端点条件下，平滑使最大转角 98.88° → 45.80°、近接触 269 → 108、超出距离筛查的 O3′–P 连接 71/94 → 68/94。平滑后的逐帧直线距离为 0.254–0.272 nm，距名义步距最远约 0.086 nm，仍未达到结构验收。工件为 `artifacts/gap_benchmarks/open_path_fixed_endpoints.json`。接口与路径专项 15 项通过。
- 加入 1RXB 后的 4JRT 原全量报告已经完整写出，目标哈希匹配，含 48 个窗口。三扭转方案评价 89 条路径，A8–11 GCGG 是唯一通过的不对称单元双端窗口，两端键长 1.6034 / 1.6030 Å。晶体对称复核也未发现 2 Å 内重原子近接触。常规联合边界方案另有 A9–12 CGGG 的单端通过窗，和 GCGG 共享残基。五、六残基无通过。模板扩充参照了 4JRT 的序列覆盖，需在另一冻结留出集验证。
- 两份 RNA 工件为 `artifacts/rna_pilot/gap_benchmarks/4jrt_transfer_plus_157d_plus_438d_plus_255d_plus_420d_plus_1rxb_long_paths.json` 和 `artifacts/rna_pilot/gap_benchmarks/4jrt_A8_11_crystal_contacts.json`。
- WSL 全库回归 196 项通过、2 条既有 PyLk 回退警告。新接口和本轮验证结果保留在本地。下一步将步距约束纳入平滑候选选择，并对 4JRT 的模板扩充结果做新的冻结留出验证。

## 2026-11-20 续做：按步距预算选择固定端点平滑曲线

- 指定 `preserve_path_endpoints=True`、`path_deviation_nm` 和 `max_step_deviation_nm` 时，平滑候选先通过路径位移与实际帧步距两组条件，再按转角择优。候选筛查及最终构建使用同一个端点采样函数；在试过的路径中没有满足步距预算的候选时明确报错。未指定步距限值的旧候选规则保持原样。
- 种子 20261119、48 bp、路径位移上限 0.90 nm、步距偏差上限 0.065 nm 的对照中，最终两端误差为零，最大步距偏差为 0.06480 nm。与固定端点但未平滑的结果相比，最终帧最大转角 98.88°→93.31°，近接触 269→228，超距 O3′–P 从 71/94 降到 67/94。无步距限制的平滑转角为 45.80°，但偏差 0.08579 nm。
- 复算使用 `python -B scripts/gap_benchmarks/evaluate_open_path_bends.py --preserve-endpoints --max-step-deviation-nm 0.065 --output artifacts/gap_benchmarks/open_path_step_limited.json`。结果仍未通过原子几何筛查。下一步比较按真实放置帧转角择优的效果，核对同一步距预算内能否改善急弯而不损害路径保真。
- WSL 全库回归 197 项通过，伴随两条既有 PyLk 警告；本轮改动保留在本地。

## 2026-11-20 续做：按最终放置帧转角选择局部控制点调整

- 同时设置端点与步距约束时，用实际放置帧的最大转角排序候选。在原全局平滑候选之后，有界试探单个内部控制点向相邻点中点的移动。每个候选仍检查控制点和采样路径位移、实际帧步距和端点。无步距限值的路径沿用原筛选。
- 同一 48 bp 固定种子和 0.065 nm 步距上限下，只改变转角评分得到同一曲线。加入局部候选后，最大帧间转角从 93.31° 降至 79.41°，近接触从 228 降至 175，超距 O3′–P 仍为 67/94。两端误差为零，最大步距偏差 0.06485 nm，和原固定端点未平滑曲线配对的帧最大位移约 0.274 nm。
- 复算入口仍是 `evaluate_open_path_bends.py --preserve-endpoints --max-step-deviation-nm 0.065`。对照工件 `artifacts/gap_benchmarks/open_path_placed_turn_limited.json` 和 `artifacts/gap_benchmarks/open_path_local_control_limited.json`，两份工件的非步距约束对照逐项相同。局部候选未通过原子几何验收。
- WSL 全库回归 197 项通过、2 条既有警告。Windows 路径专项 8 项通过，含能区分局部搜索收益的固定种子断言。改动保留本地。

## 2026-11-20 续做：固定端点与步距方法的四条留出曲线

- 新增 `--seed` 以复现留出曲线。种子 20261120–20261123 沿用同一 48 bp 序列、0.90 nm 路径偏移预算与 0.065 nm 步距偏差上限。遇到步距条件无法满足时，报告写 `rejected_step_spacing` 及原因，避免把未生成的模型计为通过。四组 WSL 原子基准均退出 0。
- 相对各自固定端点、未平滑起点，四例最大转角和近接触均下降。新最大转角为 58.41°–87.27°；近接触为 111–226。两端误差均为零，最大步距偏差 0.05615–0.06498 nm，等帧最大偏移 0.148–0.597 nm。
- O3′–P 超距数依次为 75→70、74→68、78→75、69→71（各 94 条）。第四例的恶化来自长连接由 33 增到 35，短连接维持 36。四例原子几何均未过验收。下一步应改为对骨架连接也做候选比较，优先处理第四例中变长的连接，而不是继续用转角单独代表几何。
- 逐例报告位于 `artifacts/gap_benchmarks/open_path_holdout_{20261120..20261123}.json`，复算参数为 `--preserve-endpoints --max-step-deviation-nm 0.065 --seed <seed>`。
- 第四例共有三条连接跨入长距区、一条退出。变化最大的入区连接为链索引 1 的全局残基索引 64→65（DA–DC），由 1.689 Å 变为 2.120 Å。WSL 路径与生成器专项 16 项通过、2 条既有警告，本轮未重跑全库。
- 用 20261120 和 0.001 nm 步距偏差上限复核拒绝出口，程序退出 0，JSON 对相应案例明确写出 `rejected_step_spacing`，没有模型指标。

## 2026-11-20 续做：按骨架距离筛选 DNA 急弯候选

- 新增 `scripts/gap_benchmarks/screen_open_path_backbone.py`。用六档不超过 0.90 nm 的路径搜索预算产生候选。逐个构建同一序列，保留端点，复核 0.065 nm 步距、配对帧位移，并排除相对固定端点未平滑基线增加短连接、长连接、近接触、缺键或不可测连接的模型。对余下候选按实际最大转角择优。
- WSL 复查四条曲线，四例均选出更小转角的候选。此前出现反例的 20261123 在 0.15 nm 搜索预算下，转角 94.75°→88.03°、近接触 255→217、短连接 36→35、长连接 33→32。原 0.90 nm 方案因长连接增加被排除。四例仍有 67–75 条超距连接，原子筛查状态均为失败；此模式没有进入默认建模。
- 工件 `artifacts/gap_benchmarks/open_path_backbone_screen.json` 保留 24 项预算试验和每条拒绝原因。复算使用 `python -B scripts/gap_benchmarks/screen_open_path_backbone.py --seed 20261120 20261121 20261122 20261123 --output artifacts/gap_benchmarks/open_path_backbone_screen.json`。本轮只运行目标基准，未重跑全库；改进判据仍需新曲线复核。

## 2026-11-20 续做：骨架筛选的新曲线与 280D RNA 留出

- DNA 六档筛选参数冻结后，WSL 复算新种子 20261124、20261125，退出 0。前者五个候选满足步距，但短、长连接或转角比较未通过；后者六档均未找到步距兼容曲线。两例均无选中模型。后者原曲线弧长约 14.25 nm，高于 47 个步长容许下界之和 12.925 nm，但最短等弧长帧间弦仅约 0.191 nm。下一步检验在固定曲线上调整帧的弧长分配能否改善局部步距。结果见 `artifacts/gap_benchmarks/open_path_backbone_holdout.json`。
- 用 [280D](https://www.rcsb.org/structure/280D) 的 2.40 Å 晶体坐标作新 RNA 目标，输入 SHA-256 为 `b743846d5741b7268c8f910a7c07d187cbbea7442aeabc0062799bdaf5fd3be0`。冻结 4JRT 扩充后的库，WSL 预检覆盖 96/96 窗口，34 窗所有相邻步有帧候选；通过位移下界重叠预筛的组合为 8759 条。四条链的序列相同，不能当作四个独立结构验证。
- 预检工件 `artifacts/rna_pilot/gap_benchmarks/280d_transfer_plus_157d_plus_438d_plus_255d_plus_420d_plus_1rxb_frame_preflight.json`。先复算预筛剩余路径最少的四残基窗口 D39 CGCU（10 条），用 `--long-paths-only --window D 39 4 --progress`；预检不是整段验收。
- 20261125 一次几何试算在同一原始曲线上从 1001 个等弧长位置动态选点，得到端点固定的 48 个位置。逐帧弦长 0.281–0.313 nm，配对帧最大位移 0.145 nm，但最大帧转角升至 119.08°。这是步距条件可达的数值证据，尚未生成原子模型。需要同时考虑转角或比较候选，才进入公开构建接口。
- 280D D39 单窗运行句柄为 58707，原 WSL 进程已输出优化器试步警告并仍在计算；恢复时先轮询该句柄与目标窗口报告，避免重复启动。本轮未重跑全库。

## 2026-11-20 续做：在固定曲线上同时约束步距和转角

- 新增 `scripts/gap_benchmarks/probe_open_path_resampling.py`。在原始样条的有序网格上，以相邻两个帧位置为状态，搜索满足固定端点、0.065 nm 步距偏差和 0.90 nm 配对帧位移限值的 48 帧路径，最小化最大帧转角。用 14 个小网格逐项和枚举结果核对，再用实际摆放后的原子坐标检查。
- 20261125 等弧长基线最大帧转角 77.40°、最大步距偏差 0.14874 nm。1001 点网格得到 73.69°、0.06080 nm、近接触 311；2001 点得到 72.33°、0.06445 nm、近接触 348。两端均保持零偏差。相对基线近接触 360，两种都下降，但长连接为 40/37，高于基线 36。2001 点的全部超距连接为 72，低于基线 75，仍未通过原子筛查。不同网格选出的帧位置及原子结果存在差异。
- WSL 两次退出 0。工件 `artifacts/gap_benchmarks/open_path_resampling_20261125.json` 与 `artifacts/gap_benchmarks/open_path_resampling_20261125_grid2001.json`，含最终帧位置。复算用 `--seed 20261125 --grid-size 1001` 或 2001，另指定 `--output`。本轮未重跑全库。280D 原句柄 58707 最新轮询仍在运行。

## 续做：固化并上传开放路径改进

- 新开发快照 `fdff8ca0adabf8f9401b01f2bdea1cee1cc76e45` 已推送至 [Milucoloryn/mdna 的 codex/mdna-structure-modeling 分支](https://github.com/Milucoloryn/mdna/tree/codex/mdna-structure-modeling)，并用 `git ls-remote` 实查匹配。推送包含源码、测试、说明、公开基准和复算入口。本机协作记录、未选中的缓存和内部文件保存在本地。远端 `main` 为 `8fa36bfd9876c23ac76372b2a5b3a7900cc40579`。
- 从 `fdff8ca` 的 Git 归档解包运行 WSL 全量回归，197 项通过，4 条既有警告。公开 280D 坐标入库前核对字节哈希。280D D39 CGCU 的完成报告已生成：末端骨架方案评价 10 条路径，0 窗通过，未见截断。其余窗口仍处于预筛阶段。
- 本次推送是科研开发快照。急弯的路径转角与短距离近接触已有改善证据，骨架连接和一般 RNA 补缺仍限制可以声明的适用范围。复算入口和已知限制见 `docs/guide/open-path-bend-qc.md` 和 `docs/guide/release-evidence.md`。

## 续做：复核同一曲线的多组布帧候选

- 上轮为有效推进。`fdff8ca` 已提交并验证远端，工作树中的跟踪文件此前无未提交差异。本轮在 `probe_open_path_resampling.py` 增加 `--screen-backbone`，逐档保留布帧位置、实际原子几何和拒绝原因。该选项属于基准脚本。
- 以固定 48 bp 合成序列和 0.065 nm 步距偏差限值复算三条 3D 曲线。20261124 用 1001 点，20261125 用 1001 和 2001 点，20261126 用 1001 点。24 次布帧产生 17 条不同路径，均满足端点、步距和各档位移预算。所有候选均未通过相对筛查，综合原子筛查均为失败。工件为 `artifacts/gap_benchmarks/open_path_resampling_screen_{20261124_1001,20261125_1001,20261125_2001,20261126_1001}.json`。
- 20261125 的 1001 点、0.15 nm 候选把最大转角从 77.40° 降为 73.69°，近接触从 360 降为 314，长 O3′–P 连接由 36 增至 37，故未选中。新试算 20261126 的 0.15 nm 候选把转角从 98.56° 降为 75.23°，长连接维持 38，近接触从 217 增至 281，也未选中。下轮应让搜索考虑具体超差连接和近接触位置，减少仅按转角优化造成的重复候选。
- 重新运行默认单预算模式，按行核对 20261125 的 1001 点报告，与冻结的结果一致。本轮改动只涉及基准脚本和说明，执行了四组 WSL 基准与默认模式对照，未重跑全库。新增文件与修改保留在本地。

## 续做：用实际 O3′–P 超差位置修正局部布帧

- 上轮通过 24 次预算试验明确了长连接和近接触两个失败模式。本轮加 `--refine-backbone`，在 1001 点网格和 0.15 nm 配对位移限值下，从实际跨过距离窗口的链接反查相邻帧。每轮至多尝试 12 个内帧各移动一至两个网格点，最多三轮，合格时提前结束。每次重新构建原子坐标并复核路径与原子指标。
- 在 20261125 中，6 次单帧试验后选择帧索引 10 往前一个网格点。链 0 的 10→11 连接从初次布帧引入的 2.005 Å 回到窗口内。相对未平滑同端点基线，最大转角 77.40°→73.69°，近接触 360→314，短连接 39→36，长连接维持 36，最大步距偏差 0.14874→0.06080 nm，两端误差为零。这是相对筛查通过，综合原子筛查仍失败。
- 同配置复算 20261124、20261126 和新种子 20261127，三例均未通过相对筛查。20261127 有 33 次可行试验，选择 3 次移动，最终转角 71.97°→65.06°，长连接 33→38，近接触 283→293。四份报告 `artifacts/gap_benchmarks/open_path_resampling_refine_202611{24,25,26,27}.json` 均通过记录一致性核对，逐步移动可还原最终网格，端点及步距、位移约束均满足。下一步需要把产生新近接触的帧位置纳入搜索。
- 默认单预算输出与既有 1001 点报告一致。WSL 全库回归 197 项通过，2 条既有 PyLk 警告。改动和新基准保留在本地，默认构建入口沿用上一版。

## 续做：用新增原子近接触引导局部布帧

- 上轮以 20261125 的相对筛查通过取得实际进展。沿用既有 1001 点网格、0.15 nm 配对帧位移限值和 0.065 nm 步距偏差限值，几何检查增加可选的近接触原子索引输出。`--refine-contacts` 将候选中新增的近接触回映至两条链对应的帧，并把接触与超差连接指向的内帧都列入搜索。对已有近接触净增的起点，优先降低其净增量。默认原子检查输出、相对筛查和综合筛查阈值不变。
- WSL 五条曲线基准均正常结束。相对未平滑基线，仅 20261125 合格。20261127 的近接触从首次布帧 293 降回基线 283，长连接仍较基线多 5 条。新种子 20261128 最大转角从 85.98° 降到 64.43°，近接触从基线 234 降到 225，长连接从 34 增至 39。20261124 和 20261126 的初次布帧近接触分别从 249、281 降至 242、275，仍高于各自基线 210、217。五例综合原子筛查均失败。
- 工件 `artifacts/gap_benchmarks/open_path_resampling_contacts_202611{24,25,26,27,28}.json`。逐项核对五份报告，移动序列可还原最终网格、端点误差为零、步距及配对帧位移合规，报告中新近接触的原子索引对唯一且距离小于 2 Å。旧 `--refine-backbone` 的 20261125 报告与冻结输出逐行一致。WSL 全量 197 项通过、2 条既有 PyLk 警告。改动保留在本地。
- 接触回落后，20261127 和 20261128 都卡在过长连接。下一轮用这两条曲线检验能否在保持近接触筛查的前提下协调移动相邻帧，量化单帧搜索受限的程度。

## 续做：协调移动同一长连接的两个内帧

- 上轮取得可核查的进展，两个对照中近接触已回到基线或更低，但过长连接净增。本轮加入 `--refine-adjacent`，仅在长连接是唯一相对失败项时试移两个内帧，仍保持端点、0.065 nm 步距偏差限值及 0.15 nm 位移限值。原子重建和筛查用于每个可行试验。每轮先比长连接计数，再比过长量总和、近接触和转角。
- 20261127 评价 21 组双帧移动，20261128 评价 53 组。两例各累计选择三次移动，长连接分别由 38、39 降到 36，仍比未平滑基线多 3、2 条。近接触分别为 280 和 230 对，低于各自基线的 283 和 234 对。转角保持单帧阶段的 65.34° 和 64.43°。两例均达到三轮上限，因此不能判断更深搜索是否停止改善。综合原子筛查仍失败。
- 20261125 正对照按预期跳过双帧阶段，保留已有相对通过结果。WSL 三组均退出 0，报告 `artifacts/gap_benchmarks/open_path_resampling_adjacent_202611{25,27,28}.json`。逐字段核对单帧结果与冻结记录，已记录的网格移动可重建最终坐标索引，路径几何约束继续满足。本轮改动只涉及基准脚本和记录，未重跑全库，改动保留本地。后续需区分搜索轮数上限与固定刚体摆放自身的几何限制。

## 续做：增加双帧搜索轮数并区分终止原因

- 上轮通过实际双帧移动减少了长连接，属于有效推进。新增 `--adjacent-rounds`，默认三轮。本轮把两条原曲线的轮数上限增至十轮，冻结其余参数与评分。新增逐轮候选计数和 `pair_termination`，明确区分主动停止、通过相对筛查及达到轮数上限。
- 20261127 第四轮评价 3 组可行且保持已有通过项的移动，均未改善评分，共评价 24 组。20261128 第四轮接受一次移动，总过长量由约 51.127 降至 50.969 Å，短连接由 34 降至 33，长连接仍为 36，近接触 230→231，仍低于基线 234。第五轮的 7 组可行移动没有进一步改善，全程评价 67 组。两例均在十轮上限前停止，仍未通过相对和综合原子筛查。
- WSL 两组退出 0。工件 `artifacts/gap_benchmarks/open_path_resampling_adjacent_202611{27,28}_round10.json`。前三轮逐字段与冻结报告一致，轮计数及网格移动可重建，路径约束仍满足。Windows 几何专项 8 项通过，新参数的无效组合报使用错误；本轮未重跑全量测试。改动保留本地。
- 结论限于每帧最多两个网格点、只试新增长连接两侧内帧、按当前评分逐轮取优的搜索。两条曲线都留下反向链的帧 30–29 连接超差，20261128 该连接从基线 1.886 Å 增至 2.853 Å。后续可对固定帧中心的局部朝向或骨架自由度做匹配对照，检验剩余距离超差的来源。

## 续做：固定中心回放并调整反向链超差连接的局部朝向

- 上轮实测延长搜索未降低长连接，明确了原搜索范围的局部停止点。本轮提取已有固定网格帧重建函数，新增 `probe_resampled_orientation.py`，按十轮报告重放两条双链的帧及基础几何，核对源文件哈希、目标距离和原子筛查。每条评估 72 个预设方向试验，两帧均可绕各自局部轴转动。筛选要求目标回到窗口、其他连接无新增越界、整链近接触计数未增加，从中优先选择转角绝对值之和最小的候选。
- 20261127 有 10 个候选满足局部筛选，选取帧 30 单转 −5°，目标 2.078→1.610 Å，近接触 280→270 对。20261128 有 5 个满足，选取帧 30 单转 15°，目标 2.853→1.829 Å，近接触 231→223 对。两例全部中心坐标保持相同，长连接均为 36→35，仍高于各自未平滑基线 33、34。综合原子筛查均失败。距离回到窗口不能验证目标键角或扭转，原值与新值均保存。
- 两个 WSL 基准退出 0，报告 `artifacts/gap_benchmarks/open_path_resampling_orientation_202611{27,28}.json`。Windows 几何专项 8 项通过。重算默认单预算模式，输出与冻结 1001 点报告一致。本轮未重跑全量测试。改动保留本地。下一步需在固定中心下依次处理多条超差连接，并以整链角度、扭转和出窗情况复核，防止局部距离改善代替整链验收。

## 续做：多连接朝向搜索和整链角度检查

- 上轮在两条曲线都修复了特定目标，属于有效推进。本轮复用同一旋转网格，加入 `--sweep` 依次处理十轮移动报告里新增长连接。每帧相对固定输入累计旋转最多 15°，逐步要求无新增越界连接、近接触总数不增、三类连接角越界计数分别不增。原有实验对照脚本和新探针取同一角度窗口与扭转字段。窗口用于比较筛查。
- 20261127 的 3 个目标、20261128 的 2 个目标均回到 1.30–2.00 Å，固定中心逐点复核。全链长连接分别 36→32、36→33，低于各自未平滑基线 33、34；近接触分别 280→270、231→219。O3′–P–O5′ 角越界分别 69→67、69→68，其他两类不增。两例综合原子筛查均失败，且最大 C3′–O3′–P–O5′ 周期扭转改变量为 111.16° 与 117.82°。后续应定位这些大变化并检验加入扭转条件后是否仍有有效候选。
- WSL 两组正常退出。工件 `artifacts/gap_benchmarks/open_path_resampling_orientation_sweep_202611{27,28}.json`，已核对输入哈希、逐步筛选计数、累计旋转和相对筛查条件。单连接模式复算与冻结报告逐字段一致，WSL 全量 197 项和 Windows 几何专项 8 项通过，WSL 有两条既有 PyLk 警告。改动保留在本地。

## 续做：限制局部朝向搜索引起的扭转变化

- 上轮在固定中心下修复 5 个目标并量化了大扭转，属于有效推进。新增 `--torsion-cap-deg 30 60` 对照，各档从同一个冻结坐标独立出发。限制应用于全部 94 条连接的四类已测扭转，按最短周期角变化检查。报告定位无上限组最大变化：20261127 为链索引 0 残基 15→16 的 C3′–O3′–P–O5′，69.011°→−42.148°；20261128 为同一扭转类型、链索引 0 残基 29→30，−49.844°→67.978°。
- 30° 限制在 20261127 修复 3/3 目标，最大变化 26.74°，过长连接 33、近接触 273。20261128 为 0/2，未接纳调整。60° 限制在两条曲线保留全部 5 个目标，过长连接均为 33、近接触分别为 272 和 223，最大变化为 36.58° 和 47.63°。所有模型仍未通过综合原子筛查。选取 30° 和 60° 是敏感性设计，后续应按独立结构的扭转与立体化学检查，并核对允许骨架变形后能否减少整体超差。
- WSL 两组退出 0，工件 `artifacts/gap_benchmarks/open_path_resampling_torsion_caps_202611{27,28}.json`。无上限组的最终筛查、角度计数、近接触和旋转幅度与冻结记录一致；已核查两档的最大周期改变量与逐步候选计数。Windows 几何专项 8 项通过，另核查 ±180° 跨界计算和非法参数。未重跑全量测试。本地交接增加开放路径阶段入口。

## 续做：用实验同向二核苷酸对照复核朝向调整

- 上轮确定了扭转角变化上限与距离修复的关系，属于有效推进。本轮新增 `audit_resampled_orientation_torsions.py`，逐步重放无上限、30° 和 60° 三组朝向，验证固定中心、整链距离筛查与近接触计数，再按同向二核苷酸与 119D、1WQY 分开比较四维周期角 RMS 距离。参考坐标和输入几何报告均做哈希核查。每条曲线用所有试验受影响连接的并集，防止各档因评分子集不同产生差异。
- 119D 覆盖 94/94 条连接，受影响子集为 14 和 10 条。60° 档的配对距离变化中位数为 −0.48° 和 +0.91°；分别有更近/更远 7/5、3/5 条。1WQY 为 22/94，受影响子集仅覆盖 4/14 和 0/10；第一例可比的 4 条中，60° 档有 0 条更近、2 条更远。两条参考未支持普遍的扭转构象改善。该对照不用于调参，也未扩大到独立家族验证。
- WSL 重放和审计退出 0，工件 `artifacts/gap_benchmarks/open_path_orientation_reference_audit.json`。复核同一参考内各档覆盖索引一致，Windows 几何专项 8 项通过；独立小输入核对 ±180° 折返与正反向序列区分。本轮未重跑全量测试。后续应比较带实际骨架自由度的方案，继续以固定路径及参考构象偏差双重检查。

## 续做：固定碱基的骨架松弛和固定原子碰撞复核

- 上轮对照表明朝向搜索未一致改善实验扭转偏差，属于有效推进。本轮用 `probe_resampled_backbone_relaxation.py` 重放 60° 档，按 Amber14/GBn2 做 CPU 受约束最小化。去掉两个 5′ 端磷酸，用同一重原子输入比较，固定碱基、糖 C1′ 和末端残基。每档从同一加氢坐标开始，在最多 120 步内分别施加 10,000 和 1,000 kJ mol⁻¹ nm⁻² 的骨架重原子谐和约束。只做最小化。`md-env` 的 Python 3.9.23 无法导入当前包，改用 `dip2` Python 3.10.18；独立 4 bp CPU 测试验证固定原子零漂移和势能下降。
- 20261127 完成。两档短/长连接由 32/33 分别降至 0/7 和 0/3，重原子近接触 272→158、157，固定原子均零漂移。最大移动重原子位移为 10.36、10.37 Å，且三类角度中 P–O5′–C5′ 越界由 0 增至 5。综合原子筛查仍失败。10,000 档相对 119D 的已匹配 94 条连接扭转偏差中位数 47.86°→33.76°，但绝对几何仍需核验。
- `audit_backbone_relaxation_displacements.py` 重读第一组坐标，证实 129 对近接触发生于固定原子间，两档均未改变。最近的一对为残基索引 67 的 DT C4 与 68 的 DA N6，相距 0.492 Å。最大位移来自残基 71 的 DT OP1。第一组工件 `artifacts/gap_benchmarks/open_path_backbone_relaxation_20261127.json` 与 `artifacts/gap_benchmarks/open_path_backbone_relaxation_displacements_20261127.json`。Windows 几何专项 8 项通过，未重跑全量测试。
- 原 WSL 句柄 22589 已正常退出，20261128 也完成。两档短/长连接由 33/33 降至 0/5、0/2，近接触均由 223 降至 126。固定原子零漂移，其中 116 对固定原子近接触无法由当前设定改变，最近 0.503 Å。移动重原子的最大位移为 4.47、5.56 Å，综合筛查仍失败。强约束档的 119D 匹配扭转中位数 48.09°→24.61°。两例最长的初始 O3′–P 距离均出现在残基索引 75→76，分别为 10.17 和 10.35 Å。第二组有同名报告后缀 `20261128`，原子顺序、固定坐标及近接触计数均已重读核对。证据指向生成阶段的碱基碰撞和严重骨架断距，应先诊断并降低这些初始问题，再衡量松弛是否在合理位移内改善全原子结构。

## 续做：定位初始碰撞并比较固定中心的切向和相位

- 上轮已定位无法由固定碱基最小化解决的碰撞，属于有效推进。本轮新增 `probe_resampled_initial_placement.py`，核对原 60° 档的近接触数和输入哈希，将原子位置映射到帧。两例最长 O3′–P 位于反向链帧 20→19，切向变化约 65.34°、64.03°。最短固定重原子近接触分别是相邻帧 28/27 的 0.492 Å，及相隔四步的帧 19/23 的 0.503 Å。移除局部朝向调整的出弦、零相位对照，最长距离仍为 10.17、10.35 Å。
- 固定中心下试验两种切向与八档全局相位。同在 45° 相位，角平分切向把最长连接从 8.70、8.15 Å 降到 7.03、6.37 Å，同时近接触从 263、224 增至 272、232。以原 60° 档为基线，20261127 有三组候选同时减少固定原子近接触和 >5 Å 连接且总近接触不增；20261128 无组满足。32 个候选均未通过综合筛查。目前证据支持把相邻帧的连接与跨帧的碱基碰撞共同纳入放置过程。
- 两条 WSL 曲线基准正常退出，工件 `artifacts/gap_benchmarks/open_path_initial_placement_audit.json`。核对每曲线 16 组、固定中心、报告哈希及原固定原子近接触数。Windows 几何专项 8 项通过，未重跑全量测试。默认装配不改变，本轮改动保留在本地。
