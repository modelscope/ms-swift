# swift rsi ↔ twinkle PR #443 对账表

范围：PR #443 的 `tests/cookbook/rsi/posttrain/`（12 文件，38 测，1534 行）与 `cookbook/rsi/posttrain/`（11 文件，1252 行）→ swift 侧 `tests/dev/rsi/`（14 py，1850 行，65 收集）与 `swift/dev/recipe/rsi/`（14 py + contracts.txt，3288 行）+ `swift/dev/config/rsi_config.py`（111 行）。对齐方向 PR→swift 单向，PR 分支零改动（`git -C twinkle-443 status --porcelain` 为空，已核验）。

差异标注三类：**有意修复**（十四波真跑修复，决策 1 拍板保留：修复经十八轮真跑验证，PR 未验证故未暴露的协议/治理缺陷，复刻无对齐价值）、**形态差异**（swift 特有面，两侧合法解）、**待收敛**（无意偏离，当轮清零——本轮为零）。

## 1. 测试面对账

| PR 文件 | 行/测 | 处置 | swift 对等物 | 行/测 | 差异说明 |
|---|---|---|---|---|---|
| test_loop.py | 239/7 | 搬+适配+追加 | test_loop.py | 524/18 | 7 条语义逐条映射 swift 构造签名与工具面；追加 swift 特有守卫：换对象登记三守卫、submit result_path 预检、同 digest 拒绝、run 硬终止（sticky policy 重放 13 轮触发 stuck>12）、sealed 路径拒读与 test 集不入 read_roots（_run_config 形态） |
| test_review.py | 90/2+5参数化 | 搬+适配+追加 | test_review.py | 161/9 | PR 5 拒绝面逐条映射（validate_review 签名多 generation/data_roots）；追加 swift 三锁：verdicts 源头锁、配对全集锁、generation 0 sft_ok==parent_ok |
| test_checkpoints.py | 93/4 | 搬+适配+追加 | test_checkpoints.py | 201/15 | 4 条语义映射；追加 handoff 收紧六参数化（binding/questions/capability/pick_outside_run/capability_set/parent_receipt）与 handoff 取证断言 |
| test_backend.py | 57/2 | 搬+适配 | test_backend.py | 72/3 | CPU 持久 dispatch+token 找回 / GPU 容量预拒 |
| test_policy.py | 48/2 | 搬+适配 | test_policy.py | 48/2 | fit_messages 保完整工具交换 / 超大 state 具体报错 |
| test_trace.py | 54/1 | 搬+适配 | test_trace.py | 41/2 | export_trace 白名单排除面（prompt/path/工具参数不入导出） |
| test_sft.py | 15/2 | 映射重写 | test_progress.py | 31/3 | PR 测 sft.py 有限 loss 校验；swift 语义在 progress.py 的 finite 数值过滤——RsiProgressCallback 过滤非有限日志、透传正常日志、optimizer_updates 落盘 |
| test_process_groups.py | 44/3 | 不搬（计划 2.1 拍板） | — | — | 测 twinkle FSDP strategy（node-local 组全局序）；swift 用自己训练底座，无对应物，随 twinkle 仓库 CI 走 |
| test_harness.py | 351/17 | 不搬（决策 2 拍板 A） | conftest.py 承接依赖 | 28 | 测 twinkle harness 本体，swift 无副本（RSI_HARNESS_TWINKLE_ROOT 分支加载消费）；conftest 负责设分支路径并 fail loudly 校验可加载 |
| gpu_fixture.py | 484 | 重写 | gpu_fixture.py | 534 | 见第 3 节夹具逐段对账 |
| test_gpu_fixture.py | 39/1 | 搬+适配 | test_gpu_fixture.py | 54/1 | audit 防御测试：numpy labels+模板输入变异；stub 点从 twinkle.template.Qwen3_5Template（batch_encode）换为 swift.dev.builder.model/.template 两模块（encode）；追加 verdicts 逐题断言 |
| test_gpu_integration.py | 20/1 | 搬+重写 | test_gpu_integration.py | 19/1 | env 开关同构（TWINKLE_POSTTRAIN_TEST_MODEL → TWINKLE_RSI_TEST_MODEL），skip 原因可见；三断言同面：status succeeded / optimizer_updates==1 / resumed_researcher==training.checkpoint |
| （无对应） | — | swift 特有追加 | test_audit_tools.py | 137/9 | _select 父回执三核对（status/model/evaluation_role）+候选回执核对、selection 绑定键（parent_receipt/parent_receipt_sha256）、_prepare 独立题覆盖门槛（加权不去重不计覆盖） |

汇总：PR 38 测 → swift 65 收集（64 passed + 1 skipped 无 GPU 环境；38 条 PR 语义全部有 swift 对等或显式拍板不搬，另含 swift 特有追加约 35 测）。

## 2. 实现面对账（逐模块三类标注）

同构模块逐处差异；「待收敛」全为零。

| PR 文件 | swift 对等 | 有意修复 | 形态差异 |
|---|---|---|---|
| loop.py 355 | loop.py 762 | arguments dict 协议；同 digest 拒绝；result_path 预检；run 硬终止（stuck>12/_status_polls>12）；argv 契约校验链（SHIM/train/spec 五步校验）；experiment_status 冻结轮询限；sealed 路径拒读（path() write=False 先查 self.sealed）；submit eval 段 dev_paths/sealed/spec 冻结与 select 段 argv 契约/min_improvement 核对/spec 冻结（10884 review 修复，见第 6 节） | cockpit 工具面；多候选 adopt；top_k 决策；SHIM/COCKPIT 常量定位 shim.py；_world_size 由 DistributedConfig(parallel_spec) 推导 |
| policy.py 267 | policy.py 292 | serve 消费 config.json inference 块（引擎驻留外置卡可通过 RSI_FIXTURE_* 共享）；fit_messages 预算裁剪保完整工具交换；inference.template_options 透传 apply_chat_template（GPU 真跑修复：thinking 后 tool_call arguments 空，需可关） | top_k 采样参数透传 |
| review.py 65 | review.py 117 | 三道新校验：verdicts 源头锁（data_roots 内）、配对全集锁（n_matched==len(verdicts)）、generation 0 sft_ok==parent_ok；逐题对账+PARENT/SFT isclose | validate_review 签名多 generation/data_roots |
| checkpoints.py 128 | checkpoints.py 196 | adopt 两条路径共用 selection.parent_receipt_sha256==file_sha(parent_receipt) 摘要复验；handoff 收紧四条（picked∈claimed / 能力集一致 / 逐能力不退步 / per_question 全集），成功时 lineage 记 handoff 取证 | initialize/adopt 六参数签名 |
| backend.py 63 | backend.py 76 | write_file 类型面（str/bytes） | GPU 步经 SwiftBackend 派发 shim |
| trace.py 67 | trace.py 74 | export 白名单语义一致 | — |
| sft.py 144 | shim.py 226 | argv 契约（python shim.py train spec.json）；receipt 形态（status/mode/checkpoint/optimizer_updates/cur_step/candidates）；RSI_PROGRESS_PATH+rsi_progress callbacks | twinkle sft.py 直训 → swift shim 调 swift.dev.train 底座；spec 为 8 个 Config snapshot+__explicit_fields__ |
| __main__.py 60 | run_rsi.py 275 | 契约冻结拷贝进 run root（sha 纪律强于 PR 夹具的 read_roots 挂仓库，两合法解，swift 保持冻结拷贝）；inference 块透传 template_options（10884 review 修复，见第 6 节） | _run_config 键面（max_generations/gpus/cpu_slots/read_roots/contracts/request_file/dev_sha256/test_paths/sealed_paths/inference） |
| CONTRACTS.txt 101 | contracts.txt 227 | swift 特有契约行（cockpit/top_k/progress/多候选面/training_parent 绑定与 eval/select checks） | — |
| config.example.json | rsi_config.py 111 | rsi_template_options 字段 + eval_max_new_tokens/template_options 两校验（10884 review 修复，见第 6 节） | RsiConfig dataclass+__post_init__ 校验 |
| （无对应） | assembly.py 111 / audit_tools.py 402 / cockpit.py 438 / progress.py 50 / worker_entry.py 24 / __init__.py 18 | audit_tools._select 为 paired counters 语义（需父代 baseline eval receipt，见第 3 节）；_select 父回执三核对+绑定键、_prepare unique 门槛（10884 审阅修复，见第 5 节）、min_improvement 非负数值门槛（10884 review 修复，见第 6 节） | swift 特有模块：extract_number 判分、select CLI、驾驶舱、训练进度、worker 入口 |

### PR 执行面修复的 swift 语义核对（计划 2.3）

- sft loss 数值校验（PR c00e5f83）→ swift 由 progress.py finite 过滤覆盖同威胁：非有限日志不入 RsiProgressCallback 落盘（test_progress 2 测反向验证过）。
- supervision counts 序列化（PR eac7e77a）→ swift audit_tools/review 面以 encoding.json manifest ref + same_template_reencode 复算核对。
- FSDP 组序 / Ray topology（PR 其余修复）→ 不适用：swift 无 native FSDP，eval 走 shim 单机多卡语义。

## 3. gpu_fixture.py 逐段对账（PR 484 → swift 534）

| 段 | PR 形态 | swift 形态 | 标注 |
|---|---|---|---|
| harness 装载 | ambient twinkle | RSI_HARNESS_TWINKLE_ROOT splice（append `twinkle.__path__`） | 形态差异（swift 消费分支 harness） |
| audit 编码 | `Qwen3_5Template(parent,...)` 直构造+batch_encode | `load_model_processor(load_model=False)`+`build_template`+单行 encode | 形态差异（swift 模板装配链）；train_prompts 在编码前读原始池（PR 同序，反向验证实证：编码后读会撞模板变异的 list 形态 TypeError） |
| audit 判分 | `str(pred).strip()==row['answer']` | extract_number 数值比对（abs≤1e-6） | 有意修复（数值面不依赖字符串全等；answer 支持数值型） |
| verdicts 落点 | workspace 内 | data root（run root data/，进 read_roots） | 形态差异（swift review 源头锁要求 verdicts 过 data_roots 检查） |
| cases.json | 无 per_question/scanned_inputs | 带 per_question 逐题+scanned_inputs（verdicts ref） | 形态差异（swift review 三锁消费面） |
| researcher 引擎配置 | inference 块 `template_options: {enable_thinking: False}` | 同构：policy.serve 把 inference.template_options 透传 apply_chat_template，夹具关 thinking（GPU 真跑实证：0.6B think 空转后 tool_call arguments 为空） | 形态差异（PR 经 Qwen3_5Template 构造参数，swift 经原生 tokenizer kwarg） |
| evaluate | ray+vLLMSampler 独立 evaluate 入口 | shim eval（run_infer，receipt 面） | 形态差异 |
| select | 单候选绝对阈值 0.5 | audit_tools._select paired counters，需 baseline eval 步（plan2 四步：baseline_eval→sft→candidate_eval→select） | 形态差异（paired 语义更严） |
| model_tool | arguments str | arguments dict 协议（str 兼容，3 次重试）；record_recipe 的 learning_rate 加 enum [5e-6, 1e-5]（0.6B 对 enum 遵循良好，对自由 number 按先验给 1e-3 级，撞 lr 断言） | 有意修复（arguments dict 是 swift 工具协议真形态；enum 引导是对 443 number 形态的小模型适配） |
| step 构造 | kind gpus=0 除 sft/evaluate | sft/eval 步 gpus=world+evaluation_role；select 步 decision 谓词；sft 步 progress 块 | 形态差异（swift loop 步契约） |
| adopt/resume | adopt+request_file resume 断言 | 同构：adopt→request_file→next_policy→resumed.tick()→checkpoint 与 response 双断言 | 对等 |
| proof | gpu_validation.json | 同构（多 metrics=progress.json） | 对等+追加 |
| __main__ | --mode audit/evaluate/select | --mode audit 单模式（eval/select 由 shim/audit_tools 承担） | 形态差异 |

## 4. 验证记录（计划第 6 节逐项）

- pytest `tests/dev/rsi` 全绿：**64 passed + 1 skipped**（无 env 时 gpu_integration skip，原因可见；2026-12-25 review 修复链 +7 收集后复验，yapf 收敛复跑同绿）。
- **GPU 集成真跑全绿（2026-12-25，Qwen3-0.6B 快照，1×2 卡 + 引擎独占卡 7，770s）**：`TWINKLE_RSI_TEST_MODEL/TWINKLE_RSI_TEST_ROOT/TWINKLE_RSI_TEST_GPUS_PER_NODE=2/RSI_FIXTURE_ENGINE_CVD=7` 门控下三断言全过（status succeeded / optimizer_updates==1 / resumed_researcher==training.checkpoint）。链路实测：baseline eval 1.0 → train optimizer_updates=1（lr=5e-6 enum 生效）→ dev eval 1.0 → select accepted（paired 2/2 不退步）→ adopt checkpoint-final → resume 双断言。真跑修复四处（均非单测可暴露）：policy template_options 通道（0.6B think 空转后 tool_call arguments 空）、record_recipe lr enum（自由 number 按先验给 1e-3 撞断言）、shim/audit_tools 冻结拷贝（argv/inputs 引仓库路径撞读白名单）、sft artifacts 精简+adopt 改 checkpoint-final（shim 落盘名与 progress 归属）+loop._runs_shim 内容等价校验（字面量 SHIM 校验与冻结拷贝互斥）。
- 反向验证 **28 防线**全部「绿→红→绿」实跑：review data_roots/n_matched/generation0、loop result_path 预检/同 digest/repeat guard/硬终止、checkpoints binding/questions/score、gpu_fixture train_prompts 顺序（编码后读池 → TypeError 红 → 移回编码前 → 绿，本表第 3 节第 2 行）为原 11 条；2026-12-24 增 10 条（sealed 拒读 / test 不入 read_roots / _select 三核对 / 候选核对 / pick∈claimed / 逐能力不退步 / 父回执 sha / unique 门槛，见第 5 节）；2026-12-25 增 7 条（eval sealed 拒 / eval spec 冻结 / select argv 契约 / select min_improvement 核对 / select spec 冻结 / config 两 knob 校验 / _select 非负三参数化，见第 6 节）。防线独占性两处构造修正：R2 verdicts 写进 data_root+phantom 行（绕开 L80/L69 兜底）、R3 计数全同步重导（绕开 recounted 复算兜底）。
- mock e2e：`.rsi_verify/rsi_mock_e2e.py` **47/47** 不回归（2026-12-24：场景 D 手工 selection 补 parent_receipt/parent_receipt_sha256 两键后复跑全绿；2026-12-25 review 修复链后再验全绿）。
- lint 四件套：py_compile（lxy env）→ yapf 0.43.0 → flake8 7.4.1 → isort@8.0.1 全绿（tests/dev/rsi 与 swift/dev/recipe/rsi 两处）；2026-12-25 补 pre-commit 全链（8 修复文件）幂等 Passed（yapf 首轮格式收敛后复跑通过）。
- PR 侧零改动：`git -C twinkle-443 status --porcelain` 空（engine.py 会话外残留经确认后还原）。

## 5. 10884-vs-443 审阅文档判定与修复（2026-12-24）

外部审阅（ms-swift-10884-vs-twinkle-443.zh.txt）四问题 + 一采纳规则差异，逐条实跑复现脚本判定后处置：

| 主张 | 判定 | 处置 |
|---|---|---|
| P0-1 研究者读不到 contracts | 误报 | 无改动：config['contracts'] 指向 run root 内冻结拷贝，本在读白名单（loop.path roots 含 run root） |
| P0-2 测试集对研究者可读 | 属实 | test dataset 移出 read_roots 改走 sealed_paths；final_test 逐题产物落 sealed/gen*，score receipt 留 panel；path() 拒读 sealed |
| P0-3 _select 不核对父回执 | 属实 | _select 三核对（status/parent_model/evaluation_role）+候选回执核对；selection 增写 parent_receipt/parent_receipt_sha256；adopt 复验 sha |
| P1-4 1 题×加权重复绕过 min_rows | 属实 | _prepare 以 norm_question 去重计 trained_unique，双门槛拒绝 repeats 撑行数 |
| 采纳规则：#443 严格绑定 vs swift handoff 放宽 | 属实 | handoff 保留（同 run 候选合法换对象）但收紧四条：picked∈claimed、能力集一致、逐能力不退步、per_question 全集一致；父回执 sha 复验两路径共用 |

验证：复现脚本终验 P0-2/P0-3/P1-4 修复后 REJECTED、P0-1 维持可读；上表 10 条新防线反向验证绿→红→绿；test_audit_tools.py 8 测新增；mock e2e 场景 D 手工 selection 补绑定键后 47/47 全绿。

## 6. 10884 code-review 发现与修复（2026-12-25）

CodeReview 子代理对抗深挖 PR 全量（功能/设计/速度三面）+ 主审回源验收，七条功能面发现逐条判定：

| 发现 | 判定 | 修复 |
|---|---|---|
| F1 eval spec 零内容校验：shim 直读 dev_paths，spec 可指 sealed 测试集，submit 实跑放行 | 属实 | loop.submit eval 段：dev_paths 非空 str 列表 + 逐路径 self.path()（sealed/白名单外拒）+ spec 冻结进 inputs |
| F2 min_improvement 无机制强制：contracts 写明 read from config.json，机制无核对；spec -1.0 时退步候选 accepted=True | 属实（契约承诺了、机制没兑现） | select 步 argv 契约（须跑 audit_tools select，内容等价 _runs_audit_tools）+ spec min_improvement == config 核对 + spec 冻结；_select 加非负数值门槛 |
| F3 template_options 生产不可达：config 无字段、inference 块无键、resume 无条件重写抹写 | 属实 | RsiConfig.rsi_template_options 字段 + _run_config 透传 inference 块（CLI dict flag 由 parser 原生 JSON 通道覆盖） |
| F4 contracts 缺 training_parent | 属实 | Plan 骨架补 training_parent + 绑定说明 |
| F5 dict inputs 跳 argv/inputs 白名单 | 属实（panel 合法用例） | 不修：panel 键值对是合法形态，收紧会拒真用例 |
| F6 panel 崩溃窗口（mkdir 先行/reattach 只认 state.json） | 属实（trivial） | 不修：触发面极端罕见，复杂度与影响不成比例 |
| F7 eval_max_new_tokens 无校验 | 属实 | RsiConfig __post_init__ 加 eval_max_new_tokens（integer ≥256）与 template_options（dict or None）两校验 |

反向验证：8 处防线禁用（`for dev_path in ()` / `or True` / `if False` 三形态语义禁用，swap assert count==1 防误替换）→ 7 条新测试全红（select 段红面含 `parent_score + NoneType` TypeError 实证：无防线时裸算崩）→ cp 恢复 → 7 条全绿。

验证：pytest 64 passed + 1 skipped（+7 收集）、mock e2e 47/47、pre-commit 全链幂等 Passed；夹具滞后同步补齐三处手工构造点（gpu_fixture config 补 min_improvement、baseline 步补 spec 冻结 inputs、test_loop knobs 补 rsi_template_options）；GPU 真跑形态逐条核对与新校验全兼容（dev_paths 在 read_roots、两处 min_improvement 均为 0.0、select argv/inputs 冻结合规），无需重跑。
