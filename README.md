# Platform IK · 通用求解器

| 分支 | 用途 |
| --- | --- |
| [main](https://github.com/0X30EF9/platform_ik/tree/main) | 通用位置与速度 IK |
| [leju](https://github.com/0X30EF9/platform_ik/tree/leju) | 乐聚 S 系列与 Kuavo 适配 |
| [ubtech-tianyi](https://github.com/0X30EF9/platform_ik/tree/ubtech-tianyi) | 优必选天轶 TY2 能力框架与仿真 |
| [ubtech-tiangong](https://github.com/0X30EF9/platform_ik/tree/ubtech-tiangong) | 优必选天工 2 Pro 遥操作 |

本分支用 `RobotConfig` 显式指定 URDF、基座、末端和关节。原先从 `ik` 导入 `leju_dual_arm_config`、`DEFAULT_URDF_PATH` 或使用 `ik.leju_lb_*` 的项目请切换到 `leju`。该分支保留了拆分前的接口、模型和测试。版本 `v0.2.0` 的历史保持不变。

## 本地运行

安装 Python 3.10 或以上版本和 Pinocchio Python 绑定后，在仓库根目录运行以下命令。已有可用的 NumPy、SciPy 和 Pinocchio 环境时，可以直接执行第二行。

```sh
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m ik.webui --host 127.0.0.1 --port 8765
```

## 从可达目标开始

下面的例子使用测试用七轴机构。将 JSON 中的模型路径、基座、末端、可动关节及固定状态替换为目标机器人的配置即可。URDF 路径相对 JSON 文件解析，长度用米，角度用弧度。

```python
from ik import GeneralPositionIK, GeneralVelocityIK, RobotConfig, Twist

config = RobotConfig.from_json("tests/fixtures/redundant_arm.json")
position = GeneralPositionIK(config)
q = position.kinematics.nominal_q.copy()
q[0] += 0.12
target = position.forward_kinematics(q)
result = position.solve(target)
if not result.success:
    raise RuntimeError(result.message)
print(result.max_position_error, result.max_orientation_error)

velocity = GeneralVelocityIK(config, kinematics=position.kinematics)
step = velocity.solve(result.joint_positions, {"left": Twist((0.01, 0., 0.), frame="tool")})
print(step.success, step.scale)
```

## 多机型快速适配与统一控制模式

`ik.profiles` 与 `ik.control` 提供面向不同构型（4 轴 SCARA、5 轴/6 轴协作臂、7 轴冗余臂、移动导轨/升降复合臂、独立或腰部耦合双臂）与不同控制接口（`position` / `velocity` / `delta_position` / `trajectory`）的统一适配层：

```python
from ik import ControlMode, infer_profile_from_urdf

profile = infer_profile_from_urdf("tests/fixtures/redundant_arm.urdf")
controller = profile.create_controller()
target = controller.kinematics.forward_kinematics(controller.state_q)
cmd = controller.step(mode=ControlMode.POSITION, targets=target)
traj = controller.step(mode=ControlMode.TRAJECTORY, waypoints=[target])
```

- **URDF 自动发现与任务掩码**：`RobotConfig.from_urdf(..., auto_task_mode=True)` 自动识别基座、末端与运动链，支持 `TASK_MODES`（`pose`、`position_only`、`axis_free`、`orientation_only`、`position_yaw`）、自定义 6 维 `task_weights` 以及混合移动/旋转关节度量缩放。
- **机型预设与 JSON 持久化**：`infer_profile_from_urdf`、`make_6dof_cobot_profile`、`make_7dof_redundant_profile`、`make_dual_arm_profile`、`make_mobile_manipulator_profile` 与 `RobotProfile.save_json` / `from_json`。
- **驱动映射与安全限幅**：`RobotControlSpec` + `UniversalIKController` 支持自定义关节顺序、电机 ID、符号翻转、零偏、角度/长度单位转换（`rad`/`deg`、`m`/`mm`）、躯干/双臂分组载荷拆分、硬限位/速度/加速度/加加速度/单步限幅、以及 `CalibrationProfile` 标定闭环。

## 边界和维护

- `GeneralPositionIK` 默认使用 LM。冗余机构可开启 `diversity=True` 获取候选，并通过 `validator` 做额外约束校验。可选 CasADi 离线导出命令需要显式传入 `python -m ik.gen_so --config robot.json`。
- `GeneralVelocityIK` 支持独立链和共享腰部链、3D/4D/5D/6D 部分任务掩码、加速度约束、可操作度零空间优化、限位 QP 与直线跟踪。
- `ik.calibration` 提供面向真实相机的 6D 运动学自标定（`ArucoTracker` + `KinematicCalibrator` + `CalibrationProfile`）与 `GeneralPositionIK.solve_calibrated(...)`，自动固定末端共线关节零偏避免秩亏、使用多高度参考标记检测相机漂移，并对冻结文件做 SHA-256 与 URDF 指纹校验。安装可选视觉依赖：`pip install ".[vision]"`；生成可打印标定板：`python -m ik.calibration generate-markers --ids 1 10 11 12 --out markers`。
- `ik.collision` 与 `ik.motion` 提供纯 NumPy + Pinocchio 的自碰撞/障碍物有符号距离检测、解析排斥梯度、自然避障 IK、Bi-RRT 绕障路径规划与 C² 最小加加速度平滑轨迹生成（`CollisionModel` / `NaturalMotionPlanner`，已集成至 `UniversalIKController`）。
- `python -m ik.webui` 提供极简 CAD 工程界面，支持 7 类预设机型与本地 URDF/JSON 加载、碰撞胶囊与工作空间障碍物（`none`/`box`/`table`）3D 线框显示，以及一键自然避障规划与 60 FPS 回放。
- 数值求解通过仅表示满足请求的运动学约束。碰撞、执行时序、传感器标定和设备限幅由调用层检查。本分支没有设备通信入口。
- 分支维护规则见 [AGENTS.md](AGENTS.md)。

## 真机验证：CVTE CARM A3（6 轴协作臂）

已在真实 6 轴协作机械臂 **CVTE CARM A3**（`A3_DM86_C`，固件 `1.0.260819`）上完成从运动学反解校验到 **50 Hz 连续笛卡尔轨迹实机流式执行** 的端到端验证（完整配置文件、100 点真机控制器 FK 真值样本与实测 JSON 见 [`examples/carm_a3/`](examples/carm_a3/)）：

| 验证项目 | 实测指标 | 对比 / 说明 |
| :--- | :--- | :--- |
| **URDF 运动学核验**（100 组随机位姿 vs 原厂 `forward_kine`） | 位置均值 **`0.0030 mm`**（最大 `0.0039 mm`）；姿态 **`0.0002°`** | 解析参数与控制器内部运动学一致至微米级 |
| **`GeneralPositionIK` (LM)**（100 组真机可达目标） | **`100/100`** 通过，中位 **`0.140 ms`**（P95 `0.253 ms`），最大误差 `0.053 mm / 0.0056°` | 较原厂 WebSocket `inverse_kine`（中位 `0.98 ms`）快 **`7.0×`** |
| **`GeneralVelocityIK` (QP)** 50 Hz 空间圆规划（401 步，`R=55 mm, z=380 mm`） | 中位 **`0.076 ms`**（P95 `0.147 ms`），单步最大增量 `0.009 rad` | 满足 > 500 Hz 实时闭环控制预算 |
| **真机 50 Hz `track_joint` 连续轨迹执行**（8.02 s，401 步） | 实测频率 **`50.00 Hz`**（周期 P95 `20.15 ms`）；圆轨迹径向误差均值 **`0.404 mm`**（RMSE `0.429 mm`）；Z 平面度均值 **`0.085 mm`**（最大 `0.358 mm`）；末端姿态保持均值 **`0.264°`** | 原始实测报告见 [`examples/carm_a3/real_hardware_validation.json`](examples/carm_a3/real_hardware_validation.json) |

无真机环境下可直接复现 100 点 FK 核验与 LM/QP 基准：

```sh
python examples/carm_a3/bench_carm_a3.py
```
