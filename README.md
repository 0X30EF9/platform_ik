# Platform IK · 优必选天轶 TY2

本分支 `codex/ubtech-tianyi` 对应能力框架里的 `jushi/local_ik`。上游的 `tianxing` 文件名保留原样，模型内的机器人名为 `tianyi2_description`。

| 分支 | 用途 |
| --- | --- |
| [main](https://github.com/0X30EF9/platform_ik/tree/main) | 通用位置与速度 IK |
| [codex/leju](https://github.com/0X30EF9/platform_ik/tree/codex/leju) | 乐聚 S 系列与 Kuavo 适配 |
| [codex/ubtech-tianyi](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tianyi) | 优必选天轶 TY2 能力框架与仿真 |
| [codex/ubtech-tiangong](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tiangong) | 优必选天工 2 Pro 遥操作 |

## 主动避碰 IK

[交互对照](evidence/active.html) · [验证方法和适用范围](evidence/ACTIVE.md) · [求解器](ik/tianyi/avoidance.py)

右上臂接近躯干时，求解器沿冗余方向改变肘部姿态，再将解校正到原 TCP 目标。双臂轨迹使用同一目标的数值参考，回程逐渐撤销避碰偏移。候选必须通过关节限位、正运动学、步幅和路径检查。无法通过时整对拒绝。

本地双臂仿真用 `tracking.run(active=True)` 显式开启。只读影子评估可加 `--active` 并列计算原版、精修版与主动避碰版。原始求解器、服务和默认基线不变。当前仅用于离线评估，不能作为实机安全控制。

## 自碰撞与只读影子验证

打开[两个路径反例](evidence/clearance.html)，拖动滑块查看双臂交叉以及手臂与腰部重叠。详见[实测对照、数据范围与复现命令](evidence/SHADOW.md)。

- [碰撞检查器](ik/tianyi/collision.py)和[路径检查](ik/tianyi/guard.py)覆盖双臂及上躯干。MuJoCo 跟踪可显式启用检查，默认基线不变。胶囊和 20 mm 预警线均未做硬件标定。
- [影子程序](ik/tianyi/shadow.py)接收闭合录包或已有的只读遥测镜像。本次用历史静态保持反馈复核了 4,758 帧双臂候选。实时状态桥不可达，未下发运动指令。
- [此前的单臂动态回放](ik/tianyi/command_replay.py)发现精修版消除了样本中的小步突跳，但产生更多靠近躯干的候选。[主动避碰回放](ik/tianyi/active_replay.py)在可执行的连续片段中将预警次数从 121 降至 0。该批目标缺少同步反馈，仅供数值测试。

## 数据约定

基座为 `base_footprint`。目标为 `left_tcp_link` 或 `right_tcp_link` 的 4×4 齐次矩阵，平移用米，角度用弧度。每次求解一侧 7 轴。躯干四轴按 `first_leg_pitch_joint`、`second_leg_pitch_joint`、`waist_pitch_joint`、`waist_yaw_joint` 排列，固定为当帧测量值。精修版拒绝越界输入。掌心和 TCP 有固定偏置，禁止把掌心目标直接作为 TCP 目标。

- [原始求解器](ik/tianyi/tianxing_ik.py) 为 `tianyi-lm-3.1.0`，保留原始 URDF 和仅回环的数值服务脚本。[来源摘要](ik/tianyi/upstream.json) 记录文件哈希。测试和仿真不启动该服务。
- [精修入口](ik/tianyi/refine.py) 使用原版的解析雅可比、小步有界求精和独立 URDF 链复核。目标相距不超过 25 mm 且旋转差不超过 0.10 rad 时，拒绝任何超过 0.15 rad 的单轴跳变。无合格解时返回 `None`。大范围求解保留多初值回退，需另外规划路径。
- [MuJoCo 仿真](ik/tianyi/sim.py) 取自原始关节、惯量、限位。使用近似几何、合成 PD 增益和理想重力补偿。头部置零，躯干固定。跟踪程序可独立检查几何间隙，未模拟碰撞响应、接触力、手部负载或实际控制器。

## 本地复现

打开 [离线对照报告](evidence/report.html) 查看各组目标。HTML 与同目录的 WebP、JSON 一起保存即可离线浏览。

在仓库根目录激活 [环境](environment.yml)，本轮使用 Python 3.12、Pinocchio 4.0、NumPy 2.3、MuJoCo 3.3.7 和单线程 BLAS。全部命令运行结束后退出。默认测试会在没有可选依赖时跳过第三方求解器实跑，仍核对报告输入。

```sh
python -B -m ik.tianyi.refine
python -B -m ik.tianyi.validate_margin
python -B -m ik.tianyi.tracking --render evidence/ty2-tracking.webp
python -B -m ik.tianyi.sim --render evidence/tianyi.png
```

复现开源对照时，在上述环境的独立副本安装 [Mink 依赖](requirements-compare.txt) 和 [Pink 依赖](requirements-pink.txt)。本次使用隔离的 Python 模块目录，复用已有的 Pinocchio 和 MuJoCo。三个求解器报告使用相同的请求顺序和 URDF，输入摘要不一致时，报告生成器会拒绝合并。

```sh
python -B -m ik.tianyi.compare_mink
python -B -m ik.tianyi.compare_pink
python -B -m ik.tianyi.report
python -B -m unittest discover -s tests -v
```

## 关节余量与连续性

[本轮求解器](ik/tianyi/refine.py) 保留上轮 `08b1b39` 的 `solve_pose` 作为对照。默认入口 `solve` 先求位姿。远目标的常规初值全部失败后，才允许额外尝试八个肘部姿态。微动不会走这条重试路径。服务器的求解器、服务脚本和 URDF 保持原始字节。

每次解的关节余量为七轴到上下限距离的最小值。余量低于 0.08 rad 时，沿雅可比零空间寻找能增加最小余量的短步，随后用有界 LM 修正位姿并独立做 FK 复核。改善不足、数值异常或接近降秩时保留已验证解。静止目标保持原姿态。0.08 rad 是偏好，低于 0.05 rad 用来统计风险，均不保证每次都能达到。

微动时只在余量低于 0.025 rad 且原步幅小于 0.005 rad 的情况下允许扩大最大单轴步幅，最多扩大 40% 并限于 0.005 rad。所有微动仍受 0.15 rad 的拒绝阈值约束。远目标的调整可比旧解最多多走 0.12 rad，输出只表示可达关节角，需另做轨迹规划。

[余量报告](evidence/limits.json) 对同一输入比较旧版与本轮。位置与姿态分别按 1 nm 和 1 nrad 的数值下限检查有无回退，路径则由各算法逐帧使用自己的上一条命令。

| 验证集 | 成功数，上轮 → 本轮 | 低余量数 | 最小余量，rad |
| --- | ---: | ---: | ---: |
| 固定 240 个目标 | 240 → 240 | 53 → 41 | 0 → 0.00307 |
| 回归 720 个目标 | 719 → 720 | 159 → 131 | 0 → 0.00190 |
| 独立新增 720 个目标 | 720 → 720 | 166 → 133 | 0 → 0.00094 |
| 28 条固定近限路径 | 2240 → 2240 | 2112 → 1730 | 0 → 0.00943 |
| 28 条随机近限路径 | 2240 → 2240 | 2145 → 1953 | 0 → 0.00452 |

回归组的 `8675309/left/independent_seed/12` 触发新增的肘部姿态重试，另以新随机种子复验。两组路径各 80 帧，覆盖左右每个关节的上下限，初始离限位 0.014 rad。4,480 帧都没有超过 0.15 rad 的突跳。随机路径最大单轴步幅从 0.00551 变为 0.00556 rad，最大全帧二阶差分从 0.00158 变为 0.00206 rad。连续性仍需执行层限速和限加速度，特别是低余量附近。

## 双臂动态跟踪

[仿真报告](evidence/tracking.json) 比较本轮 IK 在有无执行补偿时的表现。[上一轮原报告](evidence/tracking-baseline.json) 供直接核对。每次 6 秒，50 Hz 下发位置指令。仅使用当前目标、最近六个 IK 解和本帧开始时的仿真关节角，用速度前馈抵消 PD 响应滞后，并加有界 PI 反馈。未向控制器提供未来目标或生成目标用的关节真值。仿真物理参数保持不变，失配测试另行标注。

| 工况 | 补偿前全物理步 P95，mm | 补偿后全物理步 P95，mm |
| --- | ---: | ---: |
| 原双臂轨迹 | 2.8275 | 0.0570 |
| 非对称混合运动 | 7.0342 | 0.1491 |
| 启停 | 4.2473 | 0.0898 |
| 双臂近限位 | 1.6848 | 0.0498 |
| 只将仿真实际 Kp 降低 15% | 3.5618 | 0.0691 |
| 25 Hz 抖动 | 0.0861 | 0.0930 |

每 2 ms 取两臂中较大的 TCP 位置误差，参考点为相邻 50 Hz 目标间线性插值。原轨迹全步平均误差从 1.8074 降至 0.0255 mm。只取帧末时平均误差从 1.8236 降至 0.00243 mm，低于整段运动误差。近限位工况的最小实测关节余量从上轮未补偿的 −0.0000032 rad 提高到本轮补偿后的 0.00943 rad。25 Hz 抖动工况下指令加速度 P95 从 2.359 降至 0.888 rad/s²，跟随误差稍增。

正常指令限速 1 rad/s，限加速度 4 rad/s²。该限制作用于 50 Hz 指令，不能约束所有物理子步的实际加速度。单臂失败时双臂保持上条指令，故障保持优先于正常加速度约束。仿真假设理想编码器和重力补偿，未验证碰撞、负载、通信时延或实机安全。

![天轶双臂离线跟踪](evidence/ty2-tracking.webp)

## 同模型开源对照

[天轶](evidence/tianyi.json)、[Mink](evidence/mink.json) 和 [Pink](evidence/pink.json) 使用种子 141592 生成 240 个可达目标。三份请求摘要一致，左右各 120 个，微动、常规、近限、肘部近伸直、独立初值各 48 个。躯干按请求固定，目标关节角仅用于 FK 造题。以独立 URDF 链复核关节范围、1 mm 位置与 0.005 rad 姿态误差。低余量和精度只统计合格解。跳变列以通过的微动目标为分母。耗时包含重试和失败，不包含外部评分。

| 配置 | 合格 | 低余量 | 微动跳变 | 位置 P95，mm | 耗时 P95，ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮天轶 | 240 | 41 | 0/48 | 0.000397 | 8.47 |
| 上轮天轶 | 240 | 53 | 0/48 | 0.000478 | 8.56 |
| 能力框架原版 | 240 | 10 | 20/48 | 0.187280 | 26.19 |
| main 通用 | 240 | 11 | 19/48 | 0.058756 | 24.18 |
| Mink 单初值 | 224 | 78 | 0/48 | 0.000939 | 2.87 |
| Mink 多初值 | 240 | 81 | 0/48 | 0.000948 | 3.51 |
| Mink 单初值，硬余量 | 206 | 0 | 5/42 | 0.000993 | 3.14 |
| Mink 多初值，硬余量 | 233 | 0 | 8/45 | 0.001199 | 6.74 |
| Pink 单初值 | 224 | 78 | 0/48 | 0.000939 | 2.38 |

Mink 1.1.0 与 Pink 4.4.0 是微分 IK，此处迭代到单点目标。两者同用 DAQP、相同任务代价，单初值失败的 16 个样本完全重合。每个起点至多 32 次 QP，单次迭代限 0.30 rad。Mink 多初值失败后可再试 12 种固定姿态，硬余量组设置 0.05 rad。各实现时间预算、终止条件和重试机制不同，这组计时只反映本机配置。单点输出跨越数个弧度仍可能满足 FK，不能直接发送给真机。

## 与开源实现相比尚缺什么

1. **多任务联合约束。** 天轶已实现局部主动避碰和双臂路径检查。胶囊尚未实测标定，冗余方向受限时不保证能找到可行解。Mink 支持几何体间碰撞规避和速度约束，Pink 支持自碰撞屏障。[Mink 上游](https://github.com/kevinzakka/mink) · [Pink 屏障](https://stephane-caron.github.io/pink/barriers.html)
2. **求解耗时的上界。** 本机 Mink 多初值 P95 更短。天轶仍按顺序重试，缺乏按控制周期截止的机制。TRAC-IK 的并发求解与超时机制可作设计参考。[MoveIt 的 TRAC-IK 文档](https://moveit.picknik.ai/main/doc/how_to_guides/trac_ik/trac_ik_tutorial.html)
3. **整条轨迹的优化。** 当前补偿器只使用历史采样，无法预判前方障碍。cuRobo 能并行优化多条候选轨迹，并同时考虑碰撞与平滑度。此处只核对了 TRAC-IK 和 cuRobo 的上游资料，未做 TY2 数值跑分。[cuRobo 运动规划](https://nvlabs.github.io/curobo/latest/getting-started/motion_planning.html)

对照实现可查阅 [Mink 示例](https://github.com/kevinzakka/mink/blob/v1.1.0/examples/arm_panda.py) 和 [Pink 求解器](https://github.com/pink-kinematics/pink/blob/v4.4.0/pink/solve_ik.py)。本仓库的迭代阈值、权重与重试机制由本次适配选定。
