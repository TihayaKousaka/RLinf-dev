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
`NPROC_PER_NODE` 控制 GPU。SFT 默认上限是 16384 个完整回合 token，包含图像观测。
更长的回合用 `MAX_LENGTH` 显式调整，先确认显存是否足够。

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

`collect_parallel.py` 在单台机器上启动四个常驻教师副本，目标是 `libero_object` 的 10 个任务各获得 50 条合格成功轨迹。任务轮流分配给四个副本，各副本完成分配的任务后释放 GPU。控制器、观测、action parser 和 SessionServer 协议沿用原生流程。

先设置 `TEACHER`、`STUDENT`、`RUN` 和 `RAY_ROOT`。Ray 会自动确定当前机器的本地地址，不需要填写主机名或 IP。启动器会自动选择空闲端口组，并检查 Ray worker 端口，不会停止已有服务。使用新的运行目录和本任务独占的短 Ray 路径；各 worker 会追加 `/w0` 到 `/w3`，追加后的完整路径不能超过 40 个字符。把下面四个物理 GPU 编号换成已经分配给你的卡。卡上有其他任务时，程序报错退出，不等待或抢占。

```bash
mkdir -p "$RUN"
python -u toolkits/pear_distill/collect_parallel.py \
  --run-dir "$RUN" --gpus 0 1 2 3 \
  --ray-root "$RAY_ROOT" \
  --teacher "$TEACHER" --student "$STUDENT" \
  --successes-per-task 50 --max-attempts-per-task 200 \
  --student-max-length 32768
```

在原命令后添加 `--dry-run`，只输出启动命令和端口分配，不启动 Ray 或使用 GPU。中断后，在原命令后添加 `--resume`，沿用原目录继续。各 worker 从 manifest 恢复已完成的尝试和成功计数；未提交的原始文件会保留，但不进入数据集。续跑需要保持模型路径、配额和四副本任务分配不变，可以更换物理 GPU 编号。

每个任务先遍历不同 reset，再重复尝试。失败、截断、非法 action 和超过 32768 个学生 token 的轨迹不占成功名额。每条合格轨迹都通过真实 4B processor 与 Swift 的 token、loss mask、图像网格和像素一致性检查；编码不一致会停止任务。每任务最多完成 200 次尝试，达到上限仍不足 50 条就明确报错，基础设施异常也会停止。单个 worker 默认最多运行七天。

查看进度不需要连接 Ray：

```bash
python toolkits/pear_distill/collect_parallel.py --run-dir "$RUN" --status
```

主进程每 15 秒更新 `status.json`。各 worker 每完成一次尝试就更新 `episodes/summary.json` 和 `episodes/manifest.jsonl`，初始化不计入回合数。原生推理日志在 `workers/worker-*/teacher.log`。各副本使用独立的 Ray 认证、端口和临时目录；清理只停止本任务的私有 Ray 进程。

所有任务达到配额后，程序只从 manifest 中标记为合格的记录生成 `dataset/train.jsonl` 和 `dataset/val.jsonl`，不会开始 SFT。验证集比例为 10%，按任务和 reset 分组，条数不保证恰好为 450 和 50。同一 reset 的重复轨迹只进入一个集合。JSONL 使用绝对图像路径，训练前不要删除原始采集目录。
