# Platform IK · 乐聚双臂

本分支 `codex/leju` 延续原仓库的乐聚实现，包含位置、四元数、速度入口、9 份 URDF 和 Kuavo 适配器。原始版本可追溯到 `d78b884`，分支起点为 `6b9516c`。进行数值测试无需连接机器人。请从仓库根目录运行下方命令。

| 分支 | 用途 |
| --- | --- |
| [main](https://github.com/0X30EF9/platform_ik/tree/main) | 通用位置与速度 IK |
| [codex/leju](https://github.com/0X30EF9/platform_ik/tree/codex/leju) | 乐聚 S 系列与 Kuavo 适配 |
| [codex/ubtech-tianyi](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tianyi) | 优必选天轶 TY2 能力框架与仿真 |
| [codex/ubtech-tiangong](https://github.com/0X30EF9/platform_ik/tree/codex/ubtech-tiangong) | 优必选天工 2 Pro 遥操作 |

## 求解器

基于 Pinocchio 构建的配置驱动、跨构型通用逆运动学（IK）引擎，同时支持：

- **通用位置 IK（`GeneralPositionIK`）**：默认采用解析雅可比 Levenberg-Marquardt + 零空间姿态/限位余量打磨 + 活跃集限位投影，双臂 7-DOF 实测 **1~4 ms** 收敛至亚毫米精度；支持 `diversity=True` SVD 零空间多分支采样与 `validator` 外部碰撞/约束复核自动恢复（支持可选 CasADi/IPOPT 与哈希 `.so` 缓存后端）。
- **通用速度 IK（`GeneralVelocityIK`）**：按独立运动学链求解 + SVD 自适应奇异阻尼 + 有界 QP 限位规避（触及单关节限位时利用冗余自由度继续平滑跟踪，不卡死），支持定向直线跟踪与零速保持。
- **任意固定基座 URDF 自动适配**：基于 `RobotConfig` 白名单配置，只需指定 `urdf_path` 和末端 frame，即可沿运动学树自动识别活动关节并锁死其余关节（包括腿部、头部、灵巧手等），自动识别双臂独立链或腰部耦合链。
- **硬件通信解耦**：ROS Bridge 控制封装在独立适配器 `ik/adapters/kuavo_ros.py`（懒加载 `roslibpy`，复用持久化 publisher，并在发布前强制校验 `IKResult.success`）。

## 项目结构

```text
platform_ik/
├── pyproject.toml
├── README.md
├── ik/
│   ├── __init__.py             # 公共导出
│   ├── types.py                # Pose / Twist / IKResult / VelocityResult / StraightLine
│   ├── config.py               # RobotConfig / EndEffectorConfig / 求解器配置与乐聚预设
│   ├── kinematics.py           # URDF 加载、白名单自动裁剪、独立/耦合链分组、线程安全 pin.Data 复用
│   ├── position_ik.py          # 通用位置 IK（毫秒级 LM 默认后端 + 可选 CasADi 后端）
│   ├── velocity_ik.py          # 通用速度 IK（QP 限位防卡死 + SVD 自适应阻尼 + 直线跟踪）
│   ├── adapters/
│   │   └── kuavo_ros.py        # 可选 Kuavo ROS Bridge 控制适配器
│   ├── leju_lb_ik.py           # 乐聚双臂位置 IK 向后兼容入口（支持 4x4 / Pose / pos+quat）
│   ├── leju_lb_q_ik.py         # 乐聚四元数目标示例入口（已与 leju_lb_ik 统一内核）
│   ├── leju_lb_velocity_ik.py  # 乐聚双臂速度 IK 向后兼容入口
│   ├── gen_so.py               # 可选 CasADi .so 离线编译工具
│   └── urdf/                   # 示例 URDF 模型（biped_s40 ~ biped_s49）
└── tests/
    ├── test_position_ik.py     # 位置 IK 精度、耗时、180° 姿态、不可达保护、s48 灵巧手测试
    ├── test_velocity_ik.py     # 乐聚双臂速度 IK 数值有限差分回归测试
    └── test_general_ik.py      # 任意 6-DOF 臂、腰部耦合双臂、QP 防限位卡死、容差与停机保持测试
```

## 快速上手

### 1. 任意新机械臂（零代码改动适配）

```python
from ik import EndEffectorConfig, GeneralPositionIK, GeneralVelocityIK, Pose, RobotConfig, Twist

config = RobotConfig(
    urdf_path="path/to/your_robot.urdf",
    base_frame="base_link",
    end_effectors=(
        EndEffectorConfig(name="ee", frame_name="tool0"),
    ),
)

pos_ik = GeneralPositionIK(config)
target = Pose.from_rpy(0, -90, 0, x=0.40, y=0.0, z=0.35, degrees=True)
res = pos_ik.solve({"ee": target})
print(res.success, res.max_position_error, res.joint_positions)

vel_ik = GeneralVelocityIK(config, kinematics=pos_ik.kinematics)
vres = vel_ik.solve(res.joint_positions, {"ee": Twist((0.02, 0.0, 0.0), frame="tool")})
print(vres.success, vres.scale, vres.joint_velocities_rad_s)
```

也可以通过 JSON 文件加载配置：`RobotConfig.from_json("robot.json")`。

### 2. 乐聚双臂预设与速度 IK

```python
from ik import GeneralPositionIK, GeneralVelocityIK, Pose, Twist, leju_dual_arm_config

cfg = leju_dual_arm_config()  # 默认 biped_s45.urdf，统一使用 zarm_{l,r}7_end_effector
pos_ik = GeneralPositionIK(cfg)
res = pos_ik.solve(
    {
        "left": Pose.from_rpy(0, -90, 0, x=0.30, y=0.25, z=0.20),
        "right": Pose.from_rpy(0, -90, 0, x=0.30, y=-0.25, z=0.20),
    }
)
print(f"success={res.success}, time={res.solve_time_s*1000:.2f}ms")
```

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```

## 可选 Docker 开发环境（`ros2-dev-workflow`）

如果不想在宿主机手动配置 Pinocchio / ROS 2 环境，可直接一键启动内置 ROS 2 Jazzy + Pinocchio + `roslibpy` + `pytest` 的可选开发容器（不影响本地原生用法）：

```bash
# Linux / macOS / WSL2：进入交互式容器终端
./scripts/run_dev.sh

# 或直接通过容器执行测试
./scripts/run_dev.sh pytest -v
```

```powershell
# Windows (PowerShell + Docker Desktop)
.\scripts\run_dev.ps1
.\scripts\run_dev.ps1 pytest -v
```

也支持在 VS Code 中直接 **Reopen in Container**（配置见 `.devcontainer/devcontainer.json`）。如需包含可选 CasADi 后端，可在构建时传 `INSTALL_CASADI=1`（或 Windows 下传 `-WithCasadi`）。
