# MDNA 化学注册与链拓扑合同实施计划

> **面向执行者：** 按任务逐项实施；每个行为改动先写能失败的测试，再做最小实现。

**目标：** 在不改变旧 DNA 调用含义的前提下，把组件化学身份、链连接规则与配对约束分开表达，并将官方标准 RNA CCD 定义整理为可复核的本地输入。

**架构：** 现有 `NucleotideDefinition` 保留为兼容视图，新的化学组件和连接定义作为通用数据合同。阶段一只建立来源可追溯的数据和输入校验，不宣称 RNA 路径结构已经可用。

**技术栈：** Python 3.10+、MDTraj、Gemmi（开发期 CCD 审计）、pytest、JSON/原始 mmCIF 数据。

**规格：** `docs/superpowers/specs/2026-10-27-nucleic-acid-path-and-gap-closure.md`

## 全局约束

- 默认 DNA 旧接口行为保持不变。
- RNA 的核糖和 DNA 的脱氧核糖分别登记；`BDNA_U` 不得作为 RNA U。
- 组件、配对规则、聚合物类型和链连接各自表达，不通过字母隐式推断。
- 注册组件包含来源和内容哈希；运行期间不联网取定义。
- CCD 理想坐标不代表聚合物构象、力场参数或实验质量。
- 不改写或覆盖原始 HDF5 模板；不安装依赖、不运行 MD。

---

### 任务 1：锁定化学合同的最小行为

**文件：**
- 修改：`tests/test_chemistry_registry.py`
- 修改：`mdna/chemistry.py`

**接口：**
- `ComponentDefinition` 表达组件身份、聚合物类型、糖/骨架化学、残基名、原子模板、键图、来源和 SHA-256。
- `LinkDefinition` 表达有向上下游端口、连接键及连接时移除的端基原子。
- 现有 `get_nucleotide_definition(code)` 与 `NUCLEOTIDE_REGISTRY` 保持兼容。

- [x] 先添加失败测试：覆盖标准 DNA/RNA 糖化学区分、未知组件拒绝、缺失连接端口拒绝及来源/坐标合同。
- [x] 用 WSL pytest 观察目标功能缺失时的失败，再执行新增合同测试和完整回归。
- [x] 实现不可变 dataclass、注册表查询/校验及线性聚合物键图；13 个旧 DNA 序列码保持兼容映射。
- [x] 执行化学合同测试和完整现有测试集；2026-11-03 最新结果为专项 24 passed、全套 66 passed，均有 2 条 PyLk Cython 回退警告。
- [x] 运行 `git diff --check`、STC 文档检查，并更新 `PROGRESS.md`。

### 任务 2：固定 RCSB CCD 来源记录

**文件：**
- 新建：`scripts/rna_pilot/audit_ccd_components.py`
- 修改：`artifacts/rna_pilot/README.md`
- 输入：`artifacts/rna_pilot/reference/ccd/{A,C,G,U}.cif`
- 测试：`tests/test_chemistry_registry.py`

**接口：**
- 脚本读取明确路径的 CCD CIF，不联网、不覆盖原文件，输出组件 ID、CCD 类型、原子/重原子数、键数、理想坐标完整率、`O2'`/`O3'`/`O5'`/磷酸端口、来源哈希和解析器版本。
- A/C/G/U 每个组件必须至少有一个有效内部键；RNA 糖原子集合须含 `O2'`；所有被纳入模板的原子坐标须为有限数。

- [ ] 为 CCD 审计解析器增加恶意/损坏输入的行为测试，验证缺组件、缺 `O2'`、缺坐标和哈希不匹配均明确失败。现有测试覆盖已打包 A/C/G/U 数据及来源哈希，不覆盖解析器对抗输入。
- [x] 新增只读审计脚本并生成 JSON 报告；脚本不生成可用于结构放置的 RNA 模板。
- [x] 在 WSL 执行审计，核对 JSON、组件计数、坐标、键端点和 CIF SHA-256。
- [x] 在 README 记录字段含义、当前计数和“非结构质量验证”限制。

### 任务 3：将现有 DNA 注册表映射到通用合同

**文件：**
- 修改：`mdna/chemistry.py`
- 修改：`mdna/generators.py`（只有注册表调用处确需适配时才修改）
- 测试：`tests/test_chemistry_registry.py`
- 回归：`tests/test_abc.py`

**接口：**
- 旧 `NucleotideDefinition` 的字段值与互补字典对外保持原值。
- 每个当前 DNA 注册项可解析为一个 `ComponentDefinition`；未有来源支持的 RNA 或 XNA 不进入可构建能力集。

- [x] 写断言覆盖 13 个代码、残基名、模板键、来源字段、糖/骨架类别和互补映射。
- [x] 观察新增行为测试失败，再实现兼容映射。
- [x] 执行注册表测试与完整 pytest 回归（包含 `tests/test_abc.py`）。
- [ ] 若发现既有代码使用有歧义字段，记录调用点并只调整本阶段涉及的接口。

### 任务 4：审查规格并冻结阶段状态

**文件：**
- 修改：`PROJECT_ENTRY.md`、`PLAN.md`、`PROGRESS.md`、`HANDOFF.md`
- 参考：`DESIGN.md` 与本规格

- [x] 对照组件、连接、数据来源、拒绝行为和支持边界，确认文档没有把拓扑图描述为 RNA 坐标构建。
- [x] 执行 `git diff --check`、STC 文档检查、目标测试、完整 pytest 和已有 DNA 运行核验。
- [x] 记录环境、命令、来源哈希、运行证据及未完成限制；没有将组件图测试记为结构科学验收。

## 后续独立计划

本计划的化学合同、13 个 DNA 适配器和 RNA CCD 数据登记已完成；CCD 审计器的损坏输入用例仍待补齐。后续独立任务是 RNA 聚合物构象坐标、标准 dsRNA 帧/路径放置、局部几何与参考结构核验、mmCIF 输出、双锚缺口闭合及有来源支持的化学扩展。RNA 端基状态派生和 `compile_rna_polymer_sequence()` 已在 2026-11-03 的增量中实现；这两项功能只产出化学拓扑图，不产出已拼接的三维模型。
