import roslibpy
import time
import numpy as np
import os,argparse
import casadi
import pinocchio as pin
from pinocchio import casadi as cpin

CASADI_CACHE = os.path.join(os.getcwd(), ".casadi_cache")
os.makedirs(CASADI_CACHE, exist_ok=True)

class LJArmIK:
    def __init__(self,urdf_path='./urdf/biped_s43.urdf', 
                  jit=True, so_path=None):
        self.urdf_path = urdf_path
        self.useJit = jit
        self.body_yaw_idx = 0
        self.init_time = 0.0
        self.total_ik_time = 0.0
        # 1. 模型加载
        model = pin.buildModelFromUrdf(urdf_path)
        self.robot = pin.RobotWrapper(model)

        self.mixed_jointsToLockIDs = [
            # ===== 腿全部锁死 =====
            "leg_l1_joint","leg_l2_joint","leg_l3_joint","leg_l4_joint","leg_l5_joint","leg_l6_joint",
            "leg_r1_joint","leg_r2_joint","leg_r3_joint","leg_r4_joint","leg_r5_joint","leg_r6_joint",

            # ===== 头锁死 =====
            "zhead_1_joint","zhead_2_joint",

        ]
        # 1️⃣ 名字 -> joint id
        joint_ids = [self.robot.model.getJointId(n) for n in self.mixed_jointsToLockIDs]
        # 2️⃣ reduced model
        reduced_model = pin.buildReducedModel(
            self.robot.model,
            joint_ids,
            pin.neutral(self.robot.model)
        ) 

        # 3️⃣ 包装回 RobotWrapper
        self.reduced_robot = pin.RobotWrapper(reduced_model)
        self.reduced_robot.data = reduced_model.createData()
        
        # print("\n===== 未被锁定的关节（Reduced Model）=====")
        # for name in self.reduced_robot.model.names:
        #     if name == "universe":
        #         continue
        #     jid = self.reduced_robot.model.getJointId(name)
        #     print(f"{name:25s} -> joint_id: {jid}")
            
        self.L_hand_id_joint = self.reduced_robot.model.getJointId('zarm_l7_joint')
        self.R_hand_id_joint = self.reduced_robot.model.getJointId('zarm_r7_joint')
        
        self.reduced_robot.model.addFrame(
            pin.Frame(
                "L_ee",
                self.L_hand_id_joint,
                pin.SE3.Identity(),
                pin.FrameType.OP_FRAME
            )
        )

        self.reduced_robot.model.addFrame(
            pin.Frame(
                "R_ee",
                self.R_hand_id_joint,
                pin.SE3.Identity(),
                pin.FrameType.OP_FRAME
            )
        )

        self.reduced_robot.data = self.reduced_robot.model.createData()

        self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")
        
        if self.L_hand_id == len(self.reduced_robot.model.frames):
            raise ValueError("L end effector frame not found")
        if self.R_hand_id == len(self.reduced_robot.model.frames):
            raise ValueError("R end effector frame not found")
        
        self.joint_indices = self._get_joint_indices()
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        
        # 2. 核心逻辑
        if so_path and os.path.exists(so_path):
            print(f"Loading external solver from {so_path}...")
            start = time.time()
            self.ik_solver_func = casadi.external('ik_solver', so_path)
            self.init_time = time.time() - start
            print("Solver loaded successfully.")
        else:
            start = time.time()
            self._setup_solver()
            self.init_time = time.time() - start
            
    #返回帧索引的字典，输入名字串，输出对应的关节索引
    def _get_joint_indices(self):
        indices = {}
        model = self.reduced_robot.model
        for j_id in range(1, model.njoints):
            joint = model.joints[j_id]
            if joint.nq == 0:
                continue
            name = model.names[j_id]
            if name == "universe":
                continue
            idx = joint.idx_q
            indices[name] = idx
        return indices

    def _setup_solver(self):

        nq = self.reduced_robot.model.nq

        cmodel = cpin.Model(self.reduced_robot.model)
        cdata = cmodel.createData()

        q = casadi.SX.sym("q", nq)
        q_init = casadi.SX.sym("q_init", nq)

        # ========= 左手目标 =========
        target_l_pos = casadi.SX.sym("target_l_pos", 3)
        target_l_quat = casadi.SX.sym("target_l_quat", 4)

        # ========= 右手目标 =========
        target_r_pos = casadi.SX.sym("target_r_pos", 3)
        target_r_quat = casadi.SX.sym("target_r_quat", 4)

        # ========= FK =========
        cpin.forwardKinematics(cmodel, cdata, q)
        cpin.updateFramePlacement(cmodel, cdata, self.L_hand_id)
        cpin.updateFramePlacement(cmodel, cdata, self.R_hand_id)

        # ========= 当前位姿 =========
        cur_pos_l = cdata.oMf[self.L_hand_id].translation
        cur_pos_r = cdata.oMf[self.R_hand_id].translation

        R_l = cdata.oMf[self.L_hand_id].rotation
        R_r = cdata.oMf[self.R_hand_id].rotation

        # ========= 四元数转旋转矩阵 =========
        target_rot_l = self._quat_to_rot_casadi(target_l_quat)
        target_rot_r = self._quat_to_rot_casadi(target_r_quat)

        # ========= 位置误差 =========
        e_p_l = cur_pos_l - target_l_pos
        e_p_r = cur_pos_r - target_r_pos

        # ========= 姿态误差 =========
        e_r_l = cpin.log3(R_l @ target_rot_l.T)
        e_r_r = cpin.log3(R_r @ target_rot_r.T)

        # ========= cost =========
        cost = (
            100 * (casadi.sumsqr(e_p_l) + casadi.sumsqr(e_p_r))
            + 10 * (casadi.sumsqr(e_r_l) + casadi.sumsqr(e_r_r))
            + 1e-5 * casadi.sumsqr(q)
            + 1e-5 * casadi.sumsqr(q - q_init)
        )

        # ========= joint limit =========
        low = self.reduced_robot.model.lowerPositionLimit.copy()
        high = self.reduced_robot.model.upperPositionLimit.copy()

        low[low < -1e10] = -100
        high[high > 1e10] = 100

        # ========= 参数 =========
        p_vec = casadi.vertcat(
            target_l_pos,
            target_l_quat,
            target_r_pos,
            target_r_quat,
            q_init
        )

        nlp = {
            'x': q,
            'f': cost,
            'p': p_vec
        }

        opts = {
            'ipopt': {
                'print_level': 0,
                'max_iter': 30,
                'tol': 1e-4,
                'acceptable_tol': 1e-3,
                'linear_solver': 'mumps'
            },
            'print_time': False,
            'jit': self.useJit,
            'compiler': 'shell',
        }

        solver = casadi.nlpsol(
            'solver',
            'ipopt',
            nlp,
            opts
        )

        res = solver(
            x0=q_init,
            p=p_vec,
            lbx=low,
            ubx=high
        )

        self.ik_solver_func = casadi.Function(
            'ik_solver',
            [
                target_l_pos,
                target_l_quat,
                target_r_pos,
                target_r_quat,
                q_init
            ],
            [res['x']]
        )

    def _quat_to_rot_casadi(self, q):

        qx = q[0]
        qy = q[1]
        qz = q[2]
        qw = q[3]

        R = casadi.vertcat(
            casadi.horzcat(
                1 - 2*(qy**2 + qz**2),
                2*(qx*qy - qz*qw),
                2*(qx*qz + qy*qw)
            ),
            casadi.horzcat(
                2*(qx*qy + qz*qw),
                1 - 2*(qx**2 + qz**2),
                2*(qy*qz - qx*qw)
            ),
            casadi.horzcat(
                2*(qx*qz - qy*qw),
                2*(qy*qz + qx*qw),
                1 - 2*(qx**2 + qy**2)
            )
        )
        return R

    def quat_to_rot_np(self, q):

        qx, qy, qz, qw = q

        R = np.array([
            [
                1 - 2*(qy*qy + qz*qz),
                2*(qx*qy - qz*qw),
                2*(qx*qz + qy*qw)
            ],
            [
                2*(qx*qy + qz*qw),
                1 - 2*(qx*qx + qz*qz),
                2*(qy*qz - qx*qw)
            ],
            [
                2*(qx*qz - qy*qw),
                2*(qy*qz + qx*qw),
                1 - 2*(qx*qx + qy*qy)
            ]
        ])

        return R

    def get_arm_q(self, q, side="r"):
        if side == "l":
            names = [
                "zarm_l1_joint","zarm_l2_joint","zarm_l3_joint",
                "zarm_l4_joint","zarm_l5_joint","zarm_l6_joint","zarm_l7_joint"
            ]
        else:
            names = [
                "zarm_r1_joint","zarm_r2_joint","zarm_r3_joint",
                "zarm_r4_joint","zarm_r5_joint","zarm_r6_joint","zarm_r7_joint"
            ]
        return np.array([q[self.joint_indices[n]] for n in names])    

    def export_so(self, output_so="ik_solver.so",condaPath='/data/conda3/envs/ik'):
        print("Generating C code...")
        c_file = "ik_solver.c"
        # 使用 CodeGenerator 自动拉入依赖（包括内部 nlpsol 所需符号）
        cg = casadi.CodeGenerator(c_file)
        # 先展开图，避免运行期再触发插件调用，生成纯数值代码
        f_expanded = self.ik_solver_func.expand()
        cg.add(f_expanded)
        cg.generate()
        
        casadi_path = os.path.dirname(casadi.__file__)
        conda_prefix = os.environ.get('CONDA_PREFIX',condaPath)
        
        inc_paths = [f"-I{conda_prefix}/include", f"-I{casadi_path}/include"]
        lib_paths = [f"-L{casadi_path}", f"-L{conda_prefix}/lib"]
        
        # 关键修复：
        # 1. 保留 -lcasadi 以解析 nlp_grad_f_checkout 等符号
        # 2. 去掉 -Wl,-Bsymbolic，避免 IPOPT 符号解析异常
        # 3. 显式设置 casadi_inf，保持与生成代码一致
        libs = ["-lcasadi", "-lipopt", "-lstdc++", "-lm"]
        rpath = f"-Wl,-rpath,{casadi_path}:{conda_prefix}/lib"
        comp_cmd = (
            f"gcc -fPIC -shared -O3 {c_file} -Dcasadi_inf=INFINITY "
            f"-o {output_so} {' '.join(inc_paths)} {' '.join(lib_paths)} {rpath} {' '.join(libs)}"
        )
        
        print(f"Executing: {comp_cmd}")
        res = os.system(comp_cmd)
        if res == 0:
            print(f"Successfully created {output_so}")
        else:
            print("Compilation failed.")

    def solve_ik(self, left_wrist, right_wrist, q_init=None, max_iters=5, pos_threshold=1e-4, ori_threshold=1e-4):
        """
        进行逆运动学求解，支持多次迭代以逼近阈值。
        :param left_wrist: 左手目标位姿 (4x4 矩阵)
        :param right_wrist: 右手目标位姿 (4x4 矩阵)
        :param q_init: 可选，作为迭代起点的关节初始值
        :param max_iters: 最大外部迭代次数
        :param pos_threshold: 位置误差阈值 (m)
        :param ori_threshold: 角度误差阈值 (rad)
        :return: 求解后的完整关节角度序列
        """
        total_start = time.time()
        if q_init is None:
            self.init_data = pin.neutral(self.reduced_robot.model)
        else:
            self.init_data = q_init
        print("nq =", self.reduced_robot.model.nq)
        iter_count = 0
        print(f"Max iterations: {max_iters}")
        dist_L = dist_R = rot_err_L = rot_err_R = 1.0
        for i in range(max_iters):
            
            iter_count = i + 1
            try:
                start_time = time.time()
                    
                sol_q_dm = self.ik_solver_func(
                    left_wrist["pos"],
                    left_wrist["quat"],
                    right_wrist["pos"],
                    right_wrist["quat"],
                    self.init_data
                )
                sol_q = np.array(sol_q_dm).flatten()
            
            # if i == max_iters -1:
                # 计算当前误差
                placement_L = self.reduced_robot.framePlacement(sol_q, self.L_hand_id)
                placement_R = self.reduced_robot.framePlacement(sol_q, self.R_hand_id)
                dist_L = np.linalg.norm(placement_L.translation - left_wrist["pos"])
                dist_R = np.linalg.norm(placement_R.translation - right_wrist["pos"])

                # 角度误差计算 (SO3 空间偏差)
                rot_err_mat_L = placement_L.rotation.T @ self.quat_to_rot_np(left_wrist["quat"])
                rot_err_mat_R = placement_R.rotation.T @ self.quat_to_rot_np(right_wrist["quat"])
                rot_err_L = np.linalg.norm(pin.log3(rot_err_mat_L))
                rot_err_R = np.linalg.norm(pin.log3(rot_err_mat_R))
                print(f"IK solve: {(time.time() - start_time)*1000:.2f} ms | iters: {iter_count}/{max_iters} | dist L:{dist_L*1000:.3f}mm R:{dist_R*1000:.3f}mm | rot err L:{rot_err_L:.4f} R:{rot_err_R:.4f}")
        
                # 更新当前解，供下次迭代（热启动）
                self.init_data = sol_q
                # 检查是否满足阈值条件 (阈值单位为 m 和 rad)
                if max(dist_L, dist_R) < pos_threshold and max(rot_err_L, rot_err_R) < ori_threshold:
                    break
             
            except Exception as e:
                print(f"IK solve iteration {i} failed: {e}")
                break

        self.total_ik_time = time.time() - total_start
        return self.init_data
        
def euler_to_homomat(roll, pitch, yaw, x=0.0, y=0.0, z=0.0, degrees=True):
    """
    欧拉角（RPY，绕X→Y→Z外旋，ROS标准） → 4×4齐次变换矩阵
    :param roll:    绕X轴旋转（横滚）
    :param pitch:   绕Y轴旋转（俯仰）
    :param yaw:     绕Z轴旋转（偏航）
    :param x:       X方向平移
    :param y:       Y方向平移
    :param z:       Z方向平移
    :param degrees: 输入是否为角度（True=角度，False=弧度）
    :return: 4x4 齐次变换矩阵 np.array
    """
    # 角度转弧度
    if degrees:
        roll = np.radians(roll)
        pitch = np.radians(pitch)
        yaw = np.radians(yaw)

    # 绕X轴旋转矩阵
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    # 绕Y轴旋转矩阵
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])

    # 绕Z轴旋转矩阵
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])

    # 旋转复合：Z * Y * X （机械臂标准顺序）
    rot_mat = Rz @ Ry @ Rx

    # 构造4x4齐次矩阵
    homomat = np.eye(4)
    homomat[:3, :3] = rot_mat
    homomat[:3, 3] = [x, y, z]

    return homomat

def euler_to_quaternion(roll, pitch, yaw, degrees=True):
    """
    欧拉角(RPY, ROS标准: X->Y->Z) 转四元数

    参数:
        roll  : 绕X轴旋转
        pitch : 绕Y轴旋转
        yaw   : 绕Z轴旋转
        degrees : True表示输入是角度，False表示弧度

    返回:
        np.array([qx, qy, qz, qw])
    """

    import numpy as np

    if degrees:
        roll = np.radians(roll)
        pitch = np.radians(pitch)
        yaw = np.radians(yaw)

    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)

    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    quat = np.array([qx, qy, qz, qw])

    # 归一化（非常重要）
    quat = quat / np.linalg.norm(quat)

    return quat

class UseIKMoveArm:
    def __init__(self, ip='192.168.1.236', port=9090,use_so=False):
        self.client = roslibpy.Ros(host=ip, port=port)
        self.client.run()
        print('ROS连接状态:', self.client.is_connected)

        self.arm_ik = LJArmIK(jit=True, so_path=self.is_use_so(use_so))
        self.joint_names = [
        "肩膀Pitch", "肩膀Roll", "肩膀Yaw",
        "肘部Pitch", "肘部Yaw",
        "腕部Pitch", "腕部Roll"
        ]
    
    # 判断是否使用.so文件,默认不使用，传参--use_so=1 来使用.so文件
    def is_use_so(self,use_so=False):
        so_path = "None"
        if use_so:
            so_path = os.path.join(CASADI_CACHE, "ik_solver.so")
            if not os.path.exists(so_path):
                print(f"Error: {so_path} not found. Run generate_ik_so.py first.")
                so_path = None
                print(f"Initializing IK Engine :{so_path}...")
            else:
                print(f"Initializing IK Engine from {so_path}...")
        else:
            print("use_so=0, skip loading .so, use Python solver instead.")
        return so_path

    # 选择控制模式 
    # 0: 保持姿势（keep pose）
    # 1: 行走时自动摆手（auto_swing_arm）
    # 2: 外部控制（external_control）
    def ros_service_control_mode_choice(self, mode: int = 2):
        service = roslibpy.Service(self.client, '/arm_traj_change_mode', 'kuavo_msgs/changeArmCtrlMode')
        request = roslibpy.ServiceRequest({'control_mode': mode})
        print("🔹 调用手臂控制模式服务...")
        response = service.call(request)
        print('服务响应:', response)
    
        # 发布关节角度到机器人
    def publish_arm_joints(self, left_arm, right_arm, delay=3):
        """
        输入：左臂7个角度 + 右臂7个角度（共14个）自动发布到 /kuavo_arm_target_poses
        """
        print(left_arm, right_arm)
        joint_values = np.concatenate([left_arm, right_arm]).tolist()
        publisher = roslibpy.Topic(self.client, "/kuavo_arm_target_poses", "kuavo_msgs/armTargetPoses")
        publisher.advertise()
        time.sleep(0.5)
        # 构造消息
        msg = {
            "times": [delay],
            # "values": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            "values": joint_values
        }
        print("✅ 发布手臂目标关节...")
        publisher.publish(msg)
        time.sleep(0.5)
        publisher.unadvertise()

    # ✅ IK 逆解主函数
    # 输入：左右手腕 4x4 齐次矩阵
    # 输出：左右臂7关节角度
    def solve_ik(self, left_target, right_target, max_iters=10):
        print("\n开始求解双臂逆运动学...")
        # 求解IK
        q_result = self.arm_ik.solve_ik(
            left_wrist=left_target,
            right_wrist=right_target,
            max_iters=max_iters
        )
        # 提取左右臂角度
        left_arm = self.arm_ik.get_arm_q(q_result, side="l")
        right_arm = self.arm_ik.get_arm_q(q_result, side="r")
        # 打印结果
        self._print_joint_angles(left_arm, right_arm)
        # 打印FK验证
        # self._check_fk_result(q_result, left_target, right_target)
        return left_arm, right_arm
    
    def convert_arms_to_deg(self, left_arm_rad, right_arm_rad):
        left_deg = np.degrees(left_arm_rad)
        right_deg = np.degrees(right_arm_rad)
        return left_deg, right_deg
    
    # 内部：FK校验结果
    def _check_fk_result(self, q_result, left_target, right_target):
        print("\n【FK 位置校验】")
        L_pos = self.arm_ik.reduced_robot.framePlacement(q_result, self.arm_ik.L_hand_id).translation
        R_pos = self.arm_ik.reduced_robot.framePlacement(q_result, self.arm_ik.R_hand_id).translation

        print(f"左手目标: {left_target[:3, 3]}")
        print(f"左手实际(Pinocchio): {L_pos}")

        print(f"\n右手目标: {right_target[:3, 3]}")
        print(f"右手实际(Pinocchio): {R_pos}")

    # 内部：打印关节角度
    def _print_joint_angles(self, left_arm, right_arm):
        print("\n【左臂7关节角度】:")
        for i, (name, angle) in enumerate(zip(self.joint_names, left_arm), 1):
            print(f"  {i}. {name:8s}: {angle:7.4f} rad ({np.degrees(angle):7.2f}°)")

        print("\n【右臂7关节角度】:")
        for i, (name, angle) in enumerate(zip(self.joint_names, right_arm), 1):
            print(f"  {i}. {name:8s}: {angle:7.4f} rad ({np.degrees(angle):7.2f}°)")



def main(use_so=False):
    move_arm = UseIKMoveArm(ip='192.168.1.136',port=9095,use_so=use_so)
    move_arm.ros_service_control_mode_choice(mode=2)  # 选择外部控制模式
    
    left_quat = euler_to_quaternion(0, -90, 0, degrees=True)
    right_quat = euler_to_quaternion(0, -90, 0, degrees=True)

    left_target = {
    "pos": np.array([0.25, 0.30, 0.30]),
    "quat": left_quat
    }

    right_target = {
        "pos": np.array([0.2, -0.35, 0.0]),
        "quat": right_quat
    }

    left_arm, right_arm = move_arm.solve_ik(left_target, right_target, max_iters=2)
    left_arm_deg, right_arm_deg = move_arm.convert_arms_to_deg(left_arm, right_arm)
    move_arm.publish_arm_joints(left_arm_deg, right_arm_deg, delay=3)
    print(f"[初始化耗时] {move_arm.arm_ik.init_time*1000:.2f} ms")
    print(f"[IK总求解耗时] {move_arm.arm_ik.total_ik_time*1000:.2f} ms")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_so", type=int, default=0, choices=[0, 1], help="1 to load cached ik_solver.so, 0 to use Python solver")
    args = parser.parse_args()
    main(use_so=bool(args.use_so))
