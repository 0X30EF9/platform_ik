# Platform IK · 优必选天工 2 Pro

本分支 `codex/ubtech-tiangong` 对应 `dzy/ik_update` 下动捕遥操作的 `tiangong2pro_official` 后端，默认任务为双臂位姿。所有回放离线执行。

| 分支 | 用途 |
| --- | --- |
| [main](https://github.com/0X30EF9/platform_ik/tree/main) | 通用位置与速度 IK |
| [codex/leju](https://github.com/0X30EF9/platform_ik/tree/codex/leju) | 乐聚 S 系列与 Kuavo 适配 |
| [codex/ubtech-tianyi](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tianyi) | 优必选天轶 TY2 能力框架与仿真 |
| [codex/ubtech-tiangong](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tiangong) | 优必选天工 2 Pro 遥操作 |

## 接口与来源

- [数值求解器](ik/tiangong/tiangong_ik.py) 和 URDF 与服务器源文件一致，见 [来源摘要](ik/tiangong/upstream.json)。离线版本用原 Python 符号问题构建 IPOPT，关闭 JIT 和视觉网格加载。未执行服务器 Linux 共享库。
- [遥操适配器](ik/tiangong/teleop_ik_ubtech_casadi.py) 保留 `pose` 和 `position_only` 两个入口，改用包内相对导入和本地数值求解器。`IKCommand.positions` 只放左 7 轴和右 7 轴，腰部由 `waist_position` 单独返回。适配器用于复现，未接通通信层。
- [精修入口](ik/tiangong/refine.py) 的 `TiangongIK.solve(seed, target)` 接收 15 维弧度向量，顺序为 `body_yaw_joint`、左臂、右臂。目标形状为 `(2,4,4)`，表示基座坐标下左右 TCP，位移用米。腕部原点到 TCP 沿局部 Z 轴为 −84.8 mm。求解器先进行腕部换算，再按双 TCP 精修。单步限幅 0.06 rad，额外检查完整 URDF 正解、关节限位与 IPOPT 末轮状态。失败返回 `(None, reason)`，回放保持上一帧。
- `refine=False` 仅作原数值候选对照。优化器状态诊断依赖 CasADi 3.7.2 的嵌套调用布局，升级后需要重跑失败测试。原始数值文件有哈希校验，换版本时同步复核来源、模型、腕部变换和测试。

## 本地复现

使用 [环境](environment.yml)，需要支持 `pinocchio.casadi` 的 Pinocchio 构建，以及 CasADi 的 IPOPT 插件。Windows 如未发现插件，可在当前已激活环境的 PowerShell 会话设置 `$env:CASADIPATH = "$env:CONDA_PREFIX\Library\bin"`。运行时限制为单线程。最后一条命令需要一份本地采集 CSV。

```sh
python -B -m unittest discover -s tests -v
python -B -m ik.tiangong.refine
python -B -m ik.tiangong.mocap_eval --capture path/to/vr_capture.csv
```

## 验证结果

[合成轨迹](evidence/tiangong.json) 覆盖常规、直臂起步和近腕部限位三段。原版与精修版均通过 480/480。另有 12 个可达大跳和 12 个不可达目标，精修版全部保持，不计作求解成功。

[动捕回放](evidence/mocap.json) 包含 11.369 秒、1,118 行。首行定义参考姿态，余下 1,117 个目标按腕部 XYZ、手部 WXYZ 相对变化映射，位移和旋转增益分别为 0.35 和 0.25。假定坐标轴对齐，起点为合成关节姿态。报告中的 256 帧高运动量窗口与全段重叠。每帧用两只手中较大的误差，阈值为 1 mm、0.01 rad。

| 全段指标 | 原始数值候选 | 精修 |
| --- | ---: | ---: |
| 通过 TCP、关节限位及步幅检查 | 1117/1117 | 1117/1117 |
| 再要求末轮 IPOPT 成功 | 1116/1117 | 1117/1117 |
| 位置残差 P95，mm | 0.03543 | 0.00004593 |
| 本次求解中位耗时，ms | 1.57 | 1.67 |

原版第 85 个目标外层给出收敛结果，但 IPOPT 末轮返回 `Invalid_Number_Detected`。精修版会拒绝此状态。两版各自沿用上一帧解，后续初值可能不同。残差只代表模型内部的拟合精度。没有做绝对动捕标定、实机轨迹验证、碰撞检测或端到端控制时延测试。
