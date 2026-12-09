# 乐聚轮臂与通用逆运动学 (Platform IK)

本项目提供基于 Pinocchio 的**通用位置 IK**与**通用速度 IK**引擎，并内置乐聚轮臂（`biped_s40` ~ `biped_s49`，含带灵巧手的 `s48`）开箱预设与兼容接口。

## 核心特性

1. **统一 TCP 定义**：位置 IK 与速度 IK 默认统一采用 URDF 中的末端执行器 `zarm_l7_end_effector` / `zarm_r7_end_effector`（如需旧版腕关节零偏移原点，可传 `use_urdf_tcp=False`）。
2. **毫秒级位置 IK**：[`GeneralPositionIK`](position_ik.py) 默认采用 Pinocchio 解析几何雅可比 + Levenberg-Marquardt + 零空间姿态保持 + 活跃集限位投影：
   - 双臂 7-DOF 独立链分别求解，单臂不可达不会影响另一臂收敛；
   - 初始化近乎零耗时，单次双臂求解通常 **1~4 ms**（相比原 CasADi+IPOPT 的 ~150ms 提升约 35~40 倍）；
   - 自动归一化四元数、处理 180° 初始姿态误差无奇点、返回结构化 `IKResult`（绝不静默吞异常）。
3. **升级版速度 IK**：[`GeneralVelocityIK`](velocity_ik.py) / [`LJArmVelocityIK`](leju_lb_velocity_ik.py)：
   - 复用线程局部 `pin.Data` 避免高频循环重复内存分配；
   - 独立链 SVD 自适应阻尼（双臂互不干扰阻尼大小）；
   - 支持 `limit_mode="qp"` 有界最小二乘模式：单关节触及限位时自动利用 7-DOF 冗余自由度保持末端速度跟踪，避免 `scale=0` 整臂卡死；
   - 支持实机编码器微小越界容差 `limit_tolerance` 与可配置 `LineTrackingConfig`。
4. **ROS 解耦**：`roslibpy` 与 `KuavoROSController`（兼容别名 `UseIKMoveArm`）独立至 [`adapters/kuavo_ros.py`](adapters/kuavo_ros.py)，离线运行与测试无需安装 ROS；复用持久化 publisher 且在未收敛时拒绝下发真机。

## 快速示例

### 位置 IK（兼容入口）

```bash
python ik/leju_lb_ik.py
python ik/leju_lb_q_ik.py
```

```python
from ik.leju_lb_ik import LJArmIK, euler_to_homomat

solver = LJArmIK()  # 默认 lm 后端（~2-4ms），统一使用 URDF TCP
left = euler_to_homomat(0, -90, 0, x=0.30, y=0.25, z=0.20)
right = euler_to_homomat(0, -90, 0, x=0.30, y=-0.25, z=0.20)
result = solver.solve_ik_result(left, right)
print(result.success, result.max_position_error, f"{result.solve_time_s*1000:.2f}ms")
```

### 双臂速度 IK 与定向直线

```python
from ik.leju_lb_velocity_ik import LJArmVelocityIK, Twist

solver = LJArmVelocityIK(joint_velocity_scale=0.05, horizon_s=0.1)
positions = dict.fromkeys(solver.required_joint_names, 0.0)
positions.update(zarm_l2_joint=0.25, zarm_l3_joint=0.15, zarm_l4_joint=-1.10)

command = Twist(linear_m_s=(0.0, 0.0, 0.03), frame="base")
result = solver.solve_velocity(positions, left=command)
print(result.success, result.scale, result.message)

line = solver.start_line(positions, "left", (1.0, 0.0, 0.0), frame="tool")
command = solver.line_twist(positions, line, speed_m_s=0.03)
result = solver.solve_velocity(positions, left=command)
```

### 可选：CasADi 后端与 `.so` 离线导出

如需使用 CasADi + IPOPT 后端并预编译按配置哈希命名的 `.so` 缓存：

```bash
python ik/gen_so.py --urdf ik/urdf/biped_s45.urdf
python ik/leju_lb_ik.py --backend casadi --use_so 1
```

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```
