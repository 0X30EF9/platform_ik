# 乐聚轮臂逆运动学 (IK) 求解器

本项目提供了针对乐聚轮臂 机器人的双臂逆运动学求解方案，基于 Pinocchio 动力学库和 CasADi 优化框架实现。主要包含基础优化版本和高性能代码生成版本。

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