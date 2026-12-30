# platform_ik 维护约定

修改前先核对 `git branch --show-current` 和 `git worktree list`。同名模块可能有不同实现。优先在对应分支的工作目录内修改和验证。

| 分支 | 职责 | 主要入口 |
| --- | --- | --- |
| `main` | 通用位置、速度 IK，显式选择模型 | `ik/position_ik.py`、`ik/velocity_ik.py` |
| `leju` | 乐聚双臂、Kuavo、S 系列模型 | `ik/leju_lb_ik.py`、`ik/leju_lb_velocity_ik.py` |
| `ubtech-tianyi` | 优必选天轶 TY2 能力框架、固定测量躯干、双臂仿真 | `ik/tianyi/` |
| `ubtech-tiangong` | 优必选天工 2 Pro 遥操作、腰部与双臂 | `ik/tiangong/` |

- 通用修复先进入 main，再按需把对应提交移植到机型分支，分别回归。机型参数和适配器在所属分支维护（`examples/` 下的公开离线复现基准除外）。历史速度 IK 分支不作为日常修改入口。
- 使用当前分支的 README 运行测试，记录模型版本、目标坐标系、单位、失败数及 FK 误差。两款优必选机型的腰部处理和 TCP 定义不同。
- 默认离线验证。控制记录、标定文件、凭据、二进制缓存与启动配置留在仓库外。不得把离线 IK 结果直接发布到真机。
