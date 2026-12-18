# Platform IK · 优必选天轶 TY2

本分支 `codex/ubtech-tianyi` 对应能力框架里的 `jushi/local_ik`。上游的 `tianxing` 文件名保留原样，模型内的机器人名为 `tianyi2_description`。

| 分支 | 用途 |
| --- | --- |
| [main](https://github.com/0X30EF9/platform_ik/tree/main) | 通用位置与速度 IK |
| [codex/leju](https://github.com/0X30EF9/platform_ik/tree/codex/leju) | 乐聚 S 系列与 Kuavo 适配 |
| [codex/ubtech-tianyi](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tianyi) | 优必选天轶 TY2 能力框架与仿真 |
| [codex/ubtech-tiangong](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tiangong) | 优必选天工 2 Pro 遥操作 |

## 数据约定

基座为 `base_footprint`。目标为 `left_tcp_link` 或 `right_tcp_link` 的 4×4 齐次矩阵，平移用米，角度用弧度。每次求解一侧 7 轴。躯干四轴按 `first_leg_pitch_joint`、`second_leg_pitch_joint`、`waist_pitch_joint`、`waist_yaw_joint` 排列，固定为当帧测量值。精修版拒绝越界输入。掌心和 TCP 有固定偏置，禁止把掌心目标直接作为 TCP 目标。

- [原始求解器](ik/tianyi/tianxing_ik.py) 为 `tianyi-lm-3.1.0`，保留原始 URDF 和仅回环的数值服务脚本。[来源摘要](ik/tianyi/upstream.json) 记录文件哈希。测试和仿真不启动该服务。
- [精修入口](ik/tianyi/refine.py) 使用原版的解析雅可比、小步有界求精和独立 URDF 链复核。目标相距不超过 25 mm 且旋转差不超过 0.10 rad 时，拒绝任何超过 0.15 rad 的单轴跳变。无合格解时返回 `None`。大范围求解保留多初值回退，需另外规划路径。
- [MuJoCo 仿真](ik/tianyi/sim.py) 取自原始关节、惯量、限位。使用近似几何、合成 PD 增益和理想重力补偿。头部置零，躯干固定。未模拟碰撞、接触、手部负载或实际控制器。

## 本地复现

在仓库根目录激活 [环境](environment.yml)。已有 Python 3.12、Pinocchio 4.0、SciPy、NumPy、MuJoCo 3.3.7、Pillow 环境时可直接运行。全部命令结束后退出。

```sh
python -B -m unittest discover -s tests -v
python -B -m ik.tianyi.refine
python -B -m ik.tianyi.sim --render evidence/tianyi.png
python -B -m ik.tianyi.tracking --render evidence/ty2-tracking.webp
```

## 结果与取舍

[单点报告](evidence/tianyi.json) 使用开发种子 420617 以外的种子 141592。左右各 120 个合成可达目标，含微动、一般、近限位、肘部近伸直和独立初值。三种算法获得相同的初值、躯干和目标。通用求解器使用同一 URDF，通过种子位姿把目标刚性变换到零躯干模型。合格条件为关节不越界，独立 FK 误差不超过 1 mm 和 0.005 rad。

| 指标 | 能力框架原版 | main 通用 | 精修 |
| --- | ---: | ---: | ---: |
| 合格目标 | 240/240 | 240/240 | 240/240 |
| 位置误差 P95，mm | 0.1873 | 0.0588 | 0.000478 |
| 48 次微动中单轴跳变超过 0.15 rad | 20 | 19 | 0 |
| 最小关节余量低于 0.05 rad 的解 | 10 | 11 | 53 |

精修的近限位解更多。任务需要限位余量时，须依据路径和硬件限制单独筛选。求解器耗时统计仅覆盖上述可达目标，不能当作控制周期上界。

[连续仿真报告](evidence/tracking.json) 用 6 秒合成双臂轨迹，50 Hz 更新位置指令，MuJoCo 步长 2 ms。每帧用上一条通过的指令作初值，单臂失败或跳变时双臂保持。300 帧均未触发保持。取每帧误差较大的手臂，平均动态跟踪误差从 1.897 mm 降到 1.824 mm，P95 从 2.851 mm 降到 2.847 mm。单点数值精度不能代表动态跟踪或真机精度。

![天轶双臂离线跟踪](evidence/ty2-tracking.webp)
