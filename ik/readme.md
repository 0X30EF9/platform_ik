# 乐聚轮臂逆运动学 (IK) 求解器

本项目提供了针对乐聚轮臂 机器人的双臂逆运动学求解方案，基于 Pinocchio 动力学库和 CasADi 优化框架实现。主要包含基础优化版本和高性能代码生成版本。

## 双臂速度 IK 与定向直线

[`LJArmVelocityIK`](leju_lb_velocity_ik.py) 用当前关节角和末端速度求解左右臂关节速度。速度求解依赖 Pinocchio 和 NumPy。默认加载仓库中的 `biped_s45.urdf`，基座坐标系为 `base_link`，末端坐标系为 `zarm_l7_end_effector` 和 `zarm_r7_end_effector`。线速度使用 m/s，角速度和关节速度使用 rad/s，关节位置使用 rad。

在仓库根目录运行以下离线示例。接入遥操作时，每个周期都应从最新的完整关节观测构造 `positions`，并按 `required_joint_names` 提供所有运动关节的位置。

```python
from ik.leju_lb_velocity_ik import LJArmVelocityIK, Twist

solver = LJArmVelocityIK(joint_velocity_scale=0.05, horizon_s=0.1)
positions = dict.fromkeys(solver.required_joint_names, 0.0)
positions.update(zarm_l2_joint=0.25, zarm_l3_joint=0.15, zarm_l4_joint=-1.10)

# 以基座坐标系为参考，给左臂 +Z 线速度。
command = Twist(linear_m_s=(0.0, 0.0, 0.03), frame="base")
result = solver.solve_velocity(positions, left=command)
print(result.success, result.joint_velocities_rad_s, result.scale, result.message)

# 固定一条起始于当前 TCP、平行于当前工具 +X 轴的直线。
line = solver.start_line(positions, "left", (1.0, 0.0, 0.0), frame="tool")
# 每个控制周期用最新观测更新速度，修正横向偏差并维持起始姿态。
command = solver.line_twist(positions, line, speed_m_s=0.03)
result = solver.solve_velocity(positions, left=command)
```

- `Twist` 的 `frame` 可取 `base` 或 `tool`，分别用基座轴和当前 TCP 轴表示速度。`angular_rad_s` 指定角速度，默认三轴为零。
- `start_line` 固定起点和方向。使用 `frame="tool"` 时，方向按开始跟踪时的工具朝向确定。切换方向时重新创建直线。
- `solve_velocity` 可单独提供 `left`、`right`，也可同时提供两臂速度。返回字典以关节名索引，包含本次请求所涉及的手臂。为满足关节速度限位和预测位置限位，速度向量按同一个 `scale` 缩放。双臂请求共用这一比例。
- 输入格式错误或关节状态无效时抛出 `ValueError`。当前姿态下无法跟踪要求的非零速度时，返回 `success=False` 和零关节速度。

从仓库根目录运行数值测试。

```bash
python -m unittest discover -s tests
```

示例和测试覆盖数值求解。接入设备需要独立的关节速度控制、碰撞检查和停止机制，实际更新频率以控制器测量为准。

## 安装依赖
```bash
conda install pinocchio=3.6.0 -c conda-forge
```

## 项目结构

- [leju_lb_ik.py](leju_lb_ik.py): 高性能 IK 引擎。支持以下特性：
    - 手动锁定无关关节（如腿部、腰部），仅对双臂进行求解。
    - 支持 CasADi 代码生成（C code generation）以导出外部求解器。
- [gen_so.py](gen_so.py): 用于将 IK 逻辑编译为 `.so` 动态库的工具脚本。编译后的求解器具有极高的执行效率（通常在 1ms 左右）。
- [urdf/](urdf/): 存放机器人的 URDF 模型、Mesh 资源及相关配置文件。

## 依赖要求

- **Python 3.10+**
- **Pinocchio**: 用于机器人模型解析与运动学计算。
- **CasADi**: 提供自动微分与优化框架接口。
- **IPOPT**: 底层非线性优化求解器。
- **GCC**: 导出 `.so` 时需要系统环境具备 C 语言编译能力。

## 快速上手


### 1. 构建高性能求解器
运行以下命令生成 `.so` 文件（默认保存在 `.casadi_cache/`）：
```bash
python gen_so.py
```

### 3. 使用生成的求解器
```bash
python leju_lb_ik.py --use_so=1 
```
默认不加载so,使用实时编译

## 开发者笔记

- **模型同步**: 在 Pinocchio 中修改 `model`（如添加 Frame）后，必须重新调用 `model.createData()`，否则会发生内存越界导致段错误。
- **求解效率**: 若需极速体验，请务必使用 `gen_so.py` 方案。
- **关节映射**: `get_arm_q` 方法可方便地从完整关节向量中提取出指定的 7 自由度手臂关节。

# 输出对比

## 未使用 `.so` 文件
(ros2_env) gaosn@REDMI:~/my_github/ik$ python3 leju_lb_ik.py --use_so=0
ROS连接状态: True
use_so=0, skip loading .so, use Python solver instead.

开始求解双臂逆运动学...

******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************

IK solve: 114.75 ms | iters: 1/10 | dist L:1.595mm R:1.596mm | rot err L:0.0010 R:0.0010
IK solve: 34.84 ms | iters: 2/10 | dist L:0.028mm R:0.028mm | rot err L:0.0000 R:0.0000

【左臂7关节角度】:
  1. 肩膀Pitch : -0.1714 rad (  -9.82°)
  2. 肩膀Roll  : -0.0886 rad (  -5.08°)
  3. 肩膀Yaw   : -0.0707 rad (  -4.05°)
  4. 肘部Pitch : -1.6699 rad ( -95.68°)
  5. 肘部Yaw   : -0.0953 rad (  -5.46°)
  6. 腕部Pitch :  0.0613 rad (   3.51°)
  7. 腕部Roll  :  0.2766 rad (  15.85°)

【右臂7关节角度】:
  1. 肩膀Pitch : -0.1714 rad (  -9.82°)
  2. 肩膀Roll  :  0.0886 rad (   5.08°)
  3. 肩膀Yaw   :  0.0707 rad (   4.05°)
  4. 肘部Pitch : -1.6708 rad ( -95.73°)
  5. 肘部Yaw   :  0.0954 rad (   5.47°)
  6. 腕部Pitch : -0.0612 rad (  -3.51°)
  7. 腕部Roll  :  0.2774 rad (  15.89°)

【FK 位置校验】
左手目标: [0.3  0.25 0.2 ]
左手实际(Pinocchio): [0.30002106 0.24999898 0.19998104]

右手目标: [ 0.3  -0.25  0.2 ]
右手实际(Pinocchio): [ 0.30002107 -0.24999897  0.19998102]
[初始化耗时] 4372.73 ms
[IK总求解耗时] 149.69 ms


## 使用 `.so` 文件
(ros2_env) gaosn@REDMI:~/my_github/ik$ python3 leju_lb_ik.py --use_so=1
ROS连接状态: True
Initializing IK Engine from /home/gaosn/my_github/ik/.casadi_cache/ik_solver.so...
Loading external solver from /home/gaosn/my_github/ik/.casadi_cache/ik_solver.so...
Solver loaded successfully.

开始求解双臂逆运动学...

******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************

IK solve: 123.92 ms | iters: 1/10 | dist L:1.595mm R:1.596mm | rot err L:0.0010 R:0.0010
IK solve: 52.14 ms | iters: 2/10 | dist L:0.028mm R:0.028mm | rot err L:0.0000 R:0.0000

【左臂7关节角度】:
  1. 肩膀Pitch : -0.1714 rad (  -9.82°)
  2. 肩膀Roll  : -0.0886 rad (  -5.08°)
  3. 肩膀Yaw   : -0.0707 rad (  -4.05°)
  4. 肘部Pitch : -1.6699 rad ( -95.68°)
  5. 肘部Yaw   : -0.0953 rad (  -5.46°)
  6. 腕部Pitch :  0.0613 rad (   3.51°)
  7. 腕部Roll  :  0.2766 rad (  15.85°)

【右臂7关节角度】:
  1. 肩膀Pitch : -0.1714 rad (  -9.82°)
  2. 肩膀Roll  :  0.0886 rad (   5.08°)
  3. 肩膀Yaw   :  0.0707 rad (   4.05°)
  4. 肘部Pitch : -1.6708 rad ( -95.73°)
  5. 肘部Yaw   :  0.0954 rad (   5.47°)
  6. 腕部Pitch : -0.0612 rad (  -3.51°)
  7. 腕部Roll  :  0.2774 rad (  15.89°)

【FK 位置校验】
左手目标: [0.3  0.25 0.2 ]
左手实际(Pinocchio): [0.30002106 0.24999898 0.19998104]

右手目标: [ 0.3  -0.25  0.2 ]
右手实际(Pinocchio): [ 0.30002107 -0.24999897  0.19998102]
[初始化耗时] 6.98 ms
[IK总求解耗时] 176.23 ms