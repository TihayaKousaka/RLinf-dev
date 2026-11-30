# 蒸馏原生 PEAR 轨迹

用 Qwen3.8-27B 在 LIBERO 中采集轨迹，筛选完整成功回合，微调 Qwen3.5-4B，
再用同一套原生推理流程评估导出的 HF checkpoint。第一版采用轨迹监督蒸馏，
不需要教师 logits。基础版 27B 不是经过 PEAR RL 训练的策略，先确认能采到成功回合，
再开始 SFT。

## 准备环境

使用 #1883 的 Qwen3.8 + LIBERO 环境，保留 Torch 2.14.1、SGLang 0.5.22 和
Transformers 5.19.0。额外的 SFT 依赖装在独立环境中，避免改动共享的 OpenPI 环境：

```bash
uv --no-config pip install -r toolkits/pear_distill/requirements.txt
```

这些版本对应 PR 的 CUDA 13 环境。加载模型前，先验证 CUDA 初始化和一次实际 GPU
运算。采集与评估需要 LIBERO，整理数据不需要启动模拟器。缓存、临时文件和 Ray
临时目录应放在空间充足的文件系统中。共享机器上用空闲端口启动私有 Ray head，
将 `RAY_ADDRESS` 设为它的具体地址，同时使用独立 `RAY_TMPDIR`、空闲的
session-server 端口，并明确指定 GPU。存在其他 Ray 集群时不要依赖自动发现；
保留当前 Ray 版本要求的认证配置。

## 跑小规模实验

激活环境后，在仓库根目录执行下面的命令，把模型和输出路径换成本机路径。
每次采集或评估都使用新的输出目录。

先采两个回合，沿用原生控制器、双相机输入和 action JSON：

```bash
MODEL=/path/to/Qwen3.8-27B OUTPUT=/path/to/teacher-episodes \
  NUM_EPISODES=2 bash toolkits/pear_distill/run.sh collect
```

默认单卡，只选 `libero_spatial` 的一个任务，最多 16 轮宏动作、24576 个回合预算 token。
小配置使用 low reasoning effort、eager 执行和 Triton attention，用于检查流程。
这组预算不用于复现论文结果。
确认显存占用后，再用 Hydra 参数扩大预算。
采集时固定模型权重，不启动训练 actor，也不按组内奖励是否相同筛选轨迹。
`summary.json` 统计所有采集回合，包括失败回合；中断的组记在 `manifest.jsonl` 中。
截断统计包括生成长度上限，以及因 token 或轮数预算结束的未完成回合。
单轮回答输出 stop 不代表机器人回合已结束。原生回合预算还会扣除后续观测的
估算 token，不只是模型生成的 token。

筛选完整成功回合，并按任务套件、任务和初始状态划分训练集与验证集：

```bash
EPISODES=/path/to/teacher-episodes OUTPUT=/path/to/dataset \
  bash toolkits/pear_distill/run.sh prepare
```

筛选结果写入 `prepare_report.json`。失败、截断、格式错误和 action 解析失败的轨迹
保留在原始目录中，不进入训练集。没有成功训练样本时，脚本会报错停止。
图像只存一份 PNG，JSONL 使用绝对路径，因此训练时仍须保留原始采集目录。

先审计真实 4B processor 的编码，再做一步全参数 BF16 SFT：

```bash
MODEL=/path/to/Qwen3.5-4B DATASET=/path/to/dataset/train.jsonl \
  OUTPUT=/path/to/sft-smoke MAX_STEPS=1 \
  bash toolkits/pear_distill/run.sh sft
```

审计检查多模态 token 长度、所有 assistant 回答的 loss mask、原生增量编码和序列上限。
编码不一致或回合过长时停止训练，不会静默裁掉目标。SFT 将 thinking 开头和 EOS 后的
换行计入 assistant 监督范围；推理时这些固定分隔符由模板预填。
系统提示、用户观测和图像 token 不计 loss。教师原始输出仍保存在回合记录中。
扩大训练时设置 `MAX_STEPS=-1` 和 `EPOCHS`，用 `CUDA_VISIBLE_DEVICES`、
`NPROC_PER_NODE` 控制 GPU。SFT 和按配额采集的默认长度统一为 32768 个学生 token，
包含完整回合的观测和分隔符。如果采集时修改了 `--student-max-length`，训练时也要
设置相同的 `MAX_LENGTH`，并先确认显存是否足够。

导出的标准 HF checkpoint 继续走原生入口评估：

```bash
MODEL=/path/to/sft-smoke/checkpoint-1 OUTPUT=/path/to/student-eval \
  bash toolkits/pear_distill/run.sh eval data.specific_reset_id=2
```

教师、基础 4B 和 SFT 4B 应使用相同的留出初始状态、动作和生成预算。
结合 `manifest.jsonl` 与逐轮记录检查成功率、action 解析错误、截断和耗时。
一步 SFT 只验证训练与导出能否衔接，不能证明蒸馏有效。

## 在共享机器上等待空卡

`small_pilot.py` 找到空卡后自动执行小规模实验。启动前会运行真实 CUDA
算子核对 GPU UUID，并将模型和仿真服务绑定到同一张物理卡。程序单独管理
私有 Ray，使用 Triton attention 和 PyTorch 采样，避免 FlashInfer JIT
调用机器上的旧 CUDA 编译器。action 协议和 SessionServer 流程保持不变。

激活原生环境后，在每台机器上启动一个探测进程。两台使用共享盘上同一个
新 `RUN` 目录；`HOST` 是各自的机器标签，`NODE_IP` 是本机内网地址，
`RAY_TEMP` 是本任务独占的短路径，不超过 40 个字符：

```bash
nohup python toolkits/pear_distill/small_pilot.py \
  --run-dir "$RUN" --host "$HOST" --node-ip "$NODE_IP" --ray-tmp "$RAY_TEMP" \
  --teacher /path/to/teacher --student /path/to/Qwen3.5-4B \
  > "$HOST-pilot.log" 2>&1 < /dev/null &
```

程序每 15 秒检查一次，最多等待 6 小时。哪台先找到空卡，就通过共享目录的
原子创建取得执行权，另一台退出。教师只跑 `libero_object` 的任务 0，最多
2 回合。有合格成功数据后，程序检查 4B 编码、评估基础 4B 一回合、训练
3 步，再用同一初始状态评估微调后的 4B 一回合。这只验证训练状态上的
过拟合，不代表未见状态的成功率。教师运行失败或没有合格成功数据时，流程
停止。失败后保留执行权记录，查清错误后换一个新目录重试。

查看状态不需要连接 Ray：

```bash
python toolkits/pear_distill/small_pilot.py --run-dir "$RUN" --status
```

状态包含当前阶段和选卡时的 GPU 快照，等待时每轮检查都会刷新，运行后在阶段切换时更新。各阶段日志、退出码分别在
`logs/`、`stages/`；CPU 预检日志在 `hosts/<host>/`。`teacher` 表示原生
子进程正在运行，也包含初始化时间。完成的回合会写入
`runs/teacher/manifest.jsonl`。

## 采集 500 条成功轨迹

`collect_parallel.py` 在单台机器上启动四个原生教师副本，共享 `libero_object`
的 10 个任务，直到每个任务都收满 50 条合格成功轨迹。worker 完成一条后，立即
领取尚未收满的任务，最后剩下的难任务也可以由多张卡共同补齐。控制器、观测、
action parser 和 SessionServer 协议保持不变。

先设置本机的 `TEACHER`、`STUDENT`、`RUN` 和 `RAY_ROOT` 路径。启动器自动识别
本机地址并选择可用的服务端口和 Ray worker 端口。使用新的运行目录和本任务独占
的短 Ray 路径：每个 worker 会追加 `/w0` 到 `/w3`，追加后不能超过 40 个字符。
把下面的四个物理 GPU 编号换成已分配的空闲卡。卡被占用时直接报错，不会停止已有服务。

```bash
mkdir -p "$RUN"
python -u toolkits/pear_distill/collect_parallel.py \
  --run-dir "$RUN" --gpus 0 1 2 3 \
  --ray-root "$RAY_ROOT" \
  --teacher "$TEACHER" --student "$STUDENT" \
  --successes-per-task 50 --max-attempts-per-task 200 \
  --student-max-length 32768
```

添加 `--dry-run` 只查看启动命令，不启动 Ray 或使用 GPU。单卡快速验证时只填一张卡，
再加上 `--task-ids 2 --successes-per-task 1 --max-attempts-per-task 1`。这一条尝试
若未获得合格成功轨迹，程序会明确报告配额不足。

### 长度预算

`--student-max-length` 同时控制学生编码审核上限、教师序列长度和生成预算。
每轮生成前，worker 用真实学生 processor 计算累计 SFT 长度，包含展开后的图像
token、观测、thinking 前缀和分隔符；预留末尾换行后，把剩余额度作为
`max_new_tokens` 上限。下一次观测已经放不下时，不再调用教师生成。

教师和学生 tokenizer 不同，所以每轮生成结束还会按学生 tokenizer 重新计数。
响应超长或触发引擎生成长度上限时，整条轨迹立即丢弃，不执行这一轮 action。
检查发生在每轮边界，没有在单次生成内部流式取消，因而单轮响应仍可能暂时超过
学生额度。丢弃的半条轨迹不参与训练；合格轨迹保留全部推理，并在末尾通过
processor 与 Swift 的 token、loss mask、图像网格和像素一致性检查。编码不一致
会停止采集。后续 SFT 使用相同的 `MAX_LENGTH`。

### 共享配额与续跑

生成前，调度器先预占一个任务成功名额和一个未被占用的 reset。收满的任务不再
采样，尚在生成的名额也会计入调度，避免四个 worker 超额采集。每个任务先遍历
不同 reset 再重复尝试，同一个 reset 不会同时分给两个活跃 worker。
各 worker 的 manifest 保存已完成尝试；共享状态保存 reset 游标和未完成领取，
进程退出后，其他 worker 可以根据进程锁回收它的名额。

失败、超长和非法 action 都计入尝试次数，但不占成功名额。每任务默认最多完成
200 次尝试，仍未收满时明确报错；基础设施异常也会停止。单个 worker 默认限时
七天，单轮生成限时 3600 秒，完整回合限时 7200 秒。可用 `--generate-timeout-s`
和 `--episode-timeout-s` 调整，回合限时必须大于生成限时。

原命令加 `--resume` 即可续跑。模型路径、任务选择、长度、配额和 worker 数量保持
不变，物理 GPU 编号、端口和超时可以调整。只恢复已完成回合，不恢复中断的仿真
或生成状态；未提交的原始文件保留，但不进入数据集。本轮共享调度需要新建 `RUN`，
不能接着旧版静态分工的运行目录续采；旧任务继续使用原工作区。

查看进度不需要连接 Ray：

```bash
python toolkits/pear_distill/collect_parallel.py --run-dir "$RUN" --status
```

主进程每 15 秒更新 `status.json`。各 worker 每完成一次尝试就更新
`episodes/summary.json` 和 `episodes/manifest.jsonl`，初始化不计入尝试次数。
原生推理日志在 `workers/worker-*/teacher.log`，共享调度状态在 `scheduler/`。
各副本使用独立的 Ray 认证、端口和临时目录，清理只停止本任务的私有 Ray 进程。

全部收满后，程序仅从 manifest 中标记为合格的记录生成 `dataset/train.jsonl`
和 `dataset/val.jsonl`，不会开始 SFT。验证集比例为 10%，同一 reset 的重复轨迹
只进入一个集合，条数不保证恰好为 450 和 50。JSONL 使用绝对图像路径，
训练前不要删除原始采集目录。

## 评估 SFT checkpoint

用四张已分配、编号连续的 GPU 测试 LIBERO Object 全部 10 个任务，每任务
50 个初始状态，共固定尝试 500 回合。把 `MODEL` 设为导出的 checkpoint，
`RUN` 设为尚不存在的目录。提供 SFT 的 `TRAIN_DATA` JSONL 后，结果会分别
统计训练中出现过的 reset 和未出现过的 reset。

```bash
python -u toolkits/pear_distill/evaluate.py \
  --model "$MODEL" --run-dir "$RUN" --train-data "$TRAIN_DATA" \
  --gpus 0 1 2 3 --episodes 500 --envs-per-gpu 8
```

程序在前台启动四个 TP1 推理副本，同时运行最多 32 个环境，沿用原生推理、
SessionServer 和宏动作执行流程。失败和丢弃的回合也计入成功率分母；基础设施
报错会停止评估，部分结果标为未完成。启动器自动识别本机地址、选择私有 Ray
端口，退出时只清理本次任务的进程。继续使用数据采集时的激活环境即可。

加 `--dry-run` 可以只检查启动命令。在另一终端查看进度：

```bash
python toolkits/pear_distill/evaluate.py --run-dir "$RUN" --status
```

`eval.log` 保存推理日志，`result.json` 保存各任务及 reset 分组的最终指标。
`episodes/manifest.jsonl` 记录已完成的尝试，原始目录保留完整推理和图像。
快速检查两个并发环境时，可改为单卡，并加上
`--episodes 2 --envs-per-gpu 2 --task-ids 0`。固定次数评估暂不支持断点续跑，
中断后需使用新目录重新评估。

## 128K Long 与 RoboDojo 采集

`long_robodojo_pear_distill_collect` 同时采集 `libero_10` 的十个任务和 RoboDojo 的
`general_pickup`、`align_blocks`。教师使用固定的 PEAR 训练版 27B checkpoint，
reasoning effort 为 xhigh。教师和学生的完整序列都以 **131072 token** 为上限，
包括 system prompt、每轮相机观测、推理和动作。程序分别用两个模型的 processor
计算长度，每轮生成采用两者剩余预算中的较小值。

### 独立安装模拟器

安装步骤参照 [RLinf RoboDojo 文档](../../docs/source-zh/rst_source/examples/embodied/robodojo.rst)。
指定全新目录，并使用文档中的安装器和镜像参数。教师推理继续使用原来的独立环境：

```bash
SIM_ROOT=/path/to/new-robodojo-install
export ROBODOJO_ASSETS_ROOT="$SIM_ROOT/assets"
bash requirements/install.sh embodied --env robodojo \
  --venv "$SIM_ROOT/venv" --use-mirror --no-root \
  --no-flash-attn --no-apex --no-natten
HF_ENDPOINT=https://hf-mirror.com "$SIM_ROOT/venv/bin/hf" download \
  RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --local-dir "$ROBODOJO_ASSETS_ROOT" --include 'Assets/**'
```

这里只下载模拟器资产，不需要 Pi_05 checkpoint，也不下载完整数据集。
当前固定版本的 runtime 支持保存的 layout set 0。
小规模配置只选两个 RoboDojo 任务各自的 layout 0。扩大 `layout_ids` 前，先检查
`Assets/Eval_Layout/RoboDojo/arx_x5/0/` 下的对应文件，并逐一验证 reset。
这组任务不等同于 PEAR 完整的 328 回合评测集。

模拟器不继承教师环境的 `LD_LIBRARY_PATH`。如果图形系统库装在独立目录，
通过 `tools.embodied_env.robodojo.library_path` 指定该目录。

### 启动混合采集

激活教师环境，并按[准备环境](#准备环境)中的要求使用独立的 RLinf Ray head。
`TEACHER` 指向之前用过的 PEAR 训练版 27B，`TEACHER_REVISION` 填写其 revision，
`STUDENT` 指向 Qwen3.5-4B。启动 Ray 前，先核对 Vulkan GPU 序号与物理 GPU placement 一致；渲染器与 CUDA
分别选择设备。下面的命令使用明确分配给本次任务的八张卡：

```bash
bash examples/embodiment/run_vlm_policy.sh long_robodojo_pear_distill_collect \
  "rollout.model.model_path=$TEACHER" \
  "actor.model.model_path=$TEACHER" \
  "actor.tokenizer.tokenizer_model=$TEACHER" \
  "rollout.model.model_revision=$TEACHER_REVISION" \
  "actor.model.model_revision=$TEACHER_REVISION" \
  "distill.student_model=$STUDENT" \
  "tools.embodied_env.robodojo.python=$SIM_ROOT/venv/bin/python" \
  "tools.embodied_env.robodojo.assets_root=$ROBODOJO_ASSETS_ROOT" \
  "tools.embodied_env.robodojo.log_dir=$OUTPUT/simulator-logs" \
  "distill.output_dir=$OUTPUT/episodes"
```

GPU 0–5 运行三个 TP2 教师副本，GPU 6–7 各运行一个模拟器 worker。
每个 worker 最多接纳六个活动回合，并缓存两个空闲场景，总活动并发从 12 起步。
默认每个任务接受一个成功回合，每个任务最多尝试 20 次。
各个 `data.task_sources` 条目可用 `success_target` 单独设置成功数。
中断后使用相同配置和输出目录，并加 `distill.resume=True` 续跑配额采集。

### 单卡快速验证

`GPU` 填写明确分配给本次任务的物理卡号，`OUTPUT` 使用新目录。
下面的命令只尝试一个回合，使用 TP1 和一个模拟器 worker，保留 131072 token 上限：

```bash
bash examples/embodiment/run_vlm_policy.sh long_robodojo_pear_distill_collect \
  "rollout.model.model_path=$TEACHER" \
  "actor.model.model_path=$TEACHER" \
  "actor.tokenizer.tokenizer_model=$TEACHER" \
  "rollout.model.model_revision=$TEACHER_REVISION" \
  "actor.model.model_revision=$TEACHER_REVISION" \
  "distill.student_model=$STUDENT" \
  "tools.embodied_env.robodojo.python=$SIM_ROOT/venv/bin/python" \
  "tools.embodied_env.robodojo.assets_root=$ROBODOJO_ASSETS_ROOT" \
  "tools.embodied_env.robodojo.log_dir=$OUTPUT/simulator-logs" \
  "distill.output_dir=$OUTPUT/episodes" \
  "cluster.component_placement.actor=$GPU" \
  "cluster.component_placement.rollout=$GPU" \
  "cluster.component_placement.reward=$GPU" \
  "distill.gpu_id=$GPU" "distill.env_gpus=[$GPU]" \
  rollout.tensor_parallel_size=1 data.rollout_batch_size=1 \
  rollout.max_running_requests=1 rollout.cuda_graph_max_bs=1 \
  rollout.sglang.max_mamba_cache_size=8 rollout.gpu_memory_utilization=0.90 \
  tools.embodied_env.num_workers=1 tools.embodied_env.max_concurrent_envs=1 \
  tools.embodied_env.max_idle_envs=0 distill.max_concurrent_episodes=1 \
  distill.successes_per_task=null distill.num_episodes=1
```

首个回合来自 LIBERO Long。测试 RoboDojo 时，再将 `data.task_sources` 改为
`[{embodiment:robodojo,tasks:[align_blocks],layout_ids:[0]}]`。
另外检查 SGLang 实际分配的 KV cache 容量：短请求运行成功不能证明完整 128K
轨迹能装入显存。

原始记录保留失败和截断回合。进入训练集的回合必须由原生环境判定成功且终止，
动作符合当前机器人的 schema，并通过学生编码审计。模拟器超时会丢弃对应回合。RoboDojo 导出保留 reset 实际返回的任务指令和三路相机图像。

整理数据后，以相同上限审计编码，并显式传给 SFT：

```bash
python toolkits/pear_distill/prepare_dataset.py \
  --episodes "$OUTPUT/episodes" --output "$OUTPUT/dataset"
python toolkits/pear_distill/validate_dataset.py \
  --model "$STUDENT" --dataset "$OUTPUT/dataset/train.jsonl" \
  --output "$OUTPUT/dataset/encoding-audit-128k.json" --max-length 131072
MODEL="$STUDENT" DATASET="$OUTPUT/dataset/train.jsonl" \
  OUTPUT="$OUTPUT/sft" MAX_LENGTH=131072 MAX_STEPS=1 \
  bash toolkits/pear_distill/run_sft.sh
```

配额采集整理数据时，加 `--accepted-only`，只读取采集器接纳的记录。上面的固定回合数验证不加此参数。

扩大采集规模前，需要在目标硬件上，用接近 131072 token 的 batch 完成一次真实
optimizer step。短样本无法验证这一长度的显存需求。


## 限制思考长度，继续当前任务

`evaluate.py` 新增三个可选参数：

```bash
--max-thinking-tokens 16384 --action-token-reserve 1024 --presence-penalty 1.5
```

默认不限制单轮思考长度，`presence_penalty` 默认为 0。开启思考上限后，SGLang
到限时输出 `</think>`，在同一次生成里继续写动作。环境不重置，之后仍执行动作、
观察新图片。每轮重新计算思考额度，同时受整条轨迹的剩余预算约束。模型提前结束
思考时，照常生成动作。单轮总生成额度由思考上限、结束标签和动作预留额度组成；
提前结束思考省下的 token 也可以用于回答。动作无效、总预算耗尽或环境失败时，
仍按原规则结束轨迹。

直接使用原生配置时，设置 `agentloop.max_thinking_tokens`、
`agentloop.action_token_reserve` 和 `algorithm.sampling_params.presence_penalty`。
同时开启 `rollout.sglang.enable_strict_thinking`，设置
`rollout.sglang.reasoning_parser=qwen3`、`rollout.sglang.grammar_backend=xgrammar`，
并保持 `rollout.detokenize=true`。评估启动器会随思考上限自动设置这些后端参数。
后端缺少严格思考控制能力时会报错，不会悄悄忽略上限。
`plan.json` 会记录这三个参数，方便比较结果。
