from leju_lb_q_ik import LJArmIK
import os

so_dir = os.path.join(os.getcwd(), ".casadi_cache")
so_path = os.path.join(so_dir, "ik_solver.so")

if not os.path.exists(so_dir):
    os.makedirs(so_dir)

arm_ik = LJArmIK(jit=False)
arm_ik.export_so(output_so=so_path,condaPath='/data/miniconda3/envs/ik')

