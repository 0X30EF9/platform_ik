"""General-purpose multi-chain position IK with fast analytic LM and optional CasADi backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pinocchio as pin

from .config import PositionIKConfig, RobotConfig
from .kinematics import RobotKinematics
from .types import IKResult, Pose


logger = logging.getLogger(__name__)


class GeneralPositionIK:
    """General position inverse kinematics solver for arbitrary fixed-base URDF robots.

    Highlights:
    - Works with any single-arm, dual-arm, or waist-coupled robot via RobotConfig.
    - Default ``lm`` backend uses Pinocchio analytical geometric Jacobians with
      active-set bound projection and nullspace posture/smoothness regularization,
      typically converging in ~0.5-3 ms in pure Python without external NLP overhead.
    - Independent kinematic chains (e.g. fixed-base left & right arms) are solved
      separately so one arm's singularity or unreachability cannot degrade the other.
    - Optional ``casadi`` backend uses smooth singularity-free Frobenius orientation
      cost, normalized quaternion inputs, config-hashed ``.so`` caching, and safe
      ``subprocess`` compilation.
    """

    def __init__(
        self,
        robot_config: RobotConfig,
        ik_config: PositionIKConfig | None = None,
        *,
        kinematics: RobotKinematics | None = None,
    ) -> None:
        self.robot_config = robot_config
        self.ik_config = ik_config or PositionIKConfig()
        self.kinematics = kinematics or RobotKinematics(robot_config)
        self.init_time_s = 0.0
        self.last_result: IKResult | None = None
        self._casadi_solvers: dict[tuple[str, ...], Any] = {}

        if self.ik_config.backend == "casadi":
            start = time.perf_counter()
            self._init_casadi_backends()
            self.init_time_s = time.perf_counter() - start

    @property
    def nq(self) -> int:
        return self.kinematics.nq

    @property
    def active_joint_names(self) -> tuple[str, ...]:
        return self.kinematics.active_joint_names

    @property
    def end_effector_names(self) -> tuple[str, ...]:
        return tuple(self.kinematics.ee_frame_ids.keys())

    def forward_kinematics(
        self,
        q: Sequence[float] | np.ndarray,
        ee_names: Sequence[str] | None = None,
    ) -> dict[str, Pose]:
        return self.kinematics.forward_kinematics(q, ee_names=ee_names)

    def get_ee_q(self, q: Sequence[float] | np.ndarray, ee_name: str) -> np.ndarray:
        return self.kinematics.get_ee_q(q, ee_name)

    def _prepare_q_init(
        self,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None,
    ) -> np.ndarray:
        if q_init is None:
            return self.kinematics.nominal_q.copy()
        if isinstance(q_init, Mapping):
            return self.kinematics.q_from_dict(q_init, require_all=False, limit_tolerance=1e-2)
        arr = np.asarray(q_init, dtype=float).reshape(-1)
        if arr.shape != (self.nq,) or not np.isfinite(arr).all():
            raise ValueError(f"q_init must be a finite vector of length {self.nq}")
        return np.clip(arr, self.kinematics.lower_limits, self.kinematics.upper_limits)

    def _normalize_targets(self, targets: Mapping[str, Any]) -> dict[str, Pose]:
        if not isinstance(targets, Mapping) or not targets:
            raise ValueError("targets must be a non-empty mapping of end-effector name -> Pose")
        normalized: dict[str, Pose] = {}
        for name, raw_pose in targets.items():
            if name not in self.kinematics.ee_frame_ids:
                raise ValueError(
                    f"unknown end-effector '{name}'; available: {self.end_effector_names}"
                )
            normalized[name] = Pose.from_any(raw_pose)
        return normalized

    def solve(
        self,
        targets: Mapping[str, Any],
        *,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        max_iterations: int | None = None,
        pos_tolerance: float | None = None,
        ori_tolerance: float | None = None,
        max_step_rad: float | None = None,
        max_restarts: int | None = None,
    ) -> IKResult:
        """Solve position IK for one or more configured end-effectors.

        Never silently swallows invalid inputs (raises ValueError); returns an
        ``IKResult`` with ``success=False`` if tolerances are not met.
        """
        t0 = time.perf_counter()
        target_poses = self._normalize_targets(targets)
        q_start = self._prepare_q_init(q_init)

        cfg = self.ik_config
        max_iter = cfg.max_iterations if max_iterations is None else int(max_iterations)
        pos_tol = cfg.pos_tolerance if pos_tolerance is None else float(pos_tolerance)
        ori_tol = cfg.ori_tolerance if ori_tolerance is None else float(ori_tolerance)
        step_cap = cfg.max_step_rad if max_step_rad is None else float(max_step_rad)
        restarts = cfg.max_restarts if max_restarts is None else int(max_restarts)
        if step_cap is not None:
            restarts = 0

        low = self.kinematics.lower_limits.copy()
        high = self.kinematics.upper_limits.copy()
        if step_cap is not None:
            low = np.maximum(low, q_start - step_cap)
            high = np.minimum(high, q_start + step_cap)

        q_sol = q_start.copy()
        total_iters = 0
        pos_errors: dict[str, float] = {}
        ori_errors: dict[str, float] = {}
        all_converged = True
        messages: list[str] = []

        # Solve each independent kinematic group separately.
        for group in self.kinematics.ee_groups:
            group_targets = {name: target_poses[name] for name in group if name in target_poses}
            if not group_targets:
                continue

            if cfg.backend == "casadi":
                g_q, g_iters, g_ok, g_pos, g_ori, g_msg = self._solve_group_casadi(
                    group, group_targets, q_sol, low, high, pos_tol, ori_tol
                )
            else:
                g_q, g_iters, g_ok, g_pos, g_ori, g_msg = self._solve_group_lm(
                    group_targets,
                    q_sol,
                    q_start,
                    low,
                    high,
                    max_iter=max_iter,
                    pos_tol=pos_tol,
                    ori_tol=ori_tol,
                    max_restarts=restarts,
                )

            q_sol = g_q
            total_iters += g_iters
            pos_errors.update(g_pos)
            ori_errors.update(g_ori)
            if not g_ok:
                all_converged = False
                messages.append(f"{'+'.join(group_targets)}: {g_msg}")

        elapsed = time.perf_counter() - t0
        result = IKResult(
            success=all_converged,
            q=q_sol,
            joint_positions=self.kinematics.q_to_dict(q_sol),
            position_errors=pos_errors,
            orientation_errors=ori_errors,
            iterations=total_iters,
            solve_time_s=elapsed,
            message="converged" if all_converged else "; ".join(messages),
        )
        self.last_result = result
        logger.debug(
            "IK solve (%s): success=%s time=%.2fms iters=%d max_pos=%.4fmm max_ori=%.4frad",
            cfg.backend,
            result.success,
            elapsed * 1000.0,
            total_iters,
            result.max_position_error * 1000.0,
            result.max_orientation_error,
        )
        return result

    # ------------------------------------------------------------------
    # Fast analytical-Jacobian Levenberg-Marquardt + nullspace backend
    # ------------------------------------------------------------------

    def _group_joint_indices(self, ee_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        q_idx_set: set[int] = set()
        for name in ee_names:
            q_idx_set.update(int(i) for i in self.kinematics.ee_q_indices[name])
        q_indices = np.array(sorted(q_idx_set), dtype=int)
        # Scalar 1-DOF joints have identical ordering in q and v.
        v_indices = np.array(
            [self.kinematics.joint_v_indices[self.kinematics.active_joint_names[i]] for i in q_indices],
            dtype=int,
        )
        return q_indices, v_indices

    def _eval_group_errors(
        self,
        q: np.ndarray,
        group_targets: Mapping[str, Pose],
        data: pin.Data,
        *,
        compute_jacobians: bool,
        v_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        w_p_sqrt = float(np.sqrt(cfg.pos_weight))
        w_r_sqrt = float(np.sqrt(cfg.ori_weight))

        if compute_jacobians:
            pin.computeJointJacobians(self.kinematics.model, data, q)
            pin.updateFramePlacements(self.kinematics.model, data)
        else:
            pin.framesForwardKinematics(self.kinematics.model, data, q)

        base_pose = data.oMf[self.kinematics.base_frame_id]
        base_inv = base_pose.inverse()
        r_base_from_world = base_pose.rotation.T

        residuals: list[np.ndarray] = []
        jac_blocks: list[np.ndarray] = []
        pos_errs: dict[str, float] = {}
        ori_errs: dict[str, float] = {}
        task_cost = 0.0

        for name, target in group_targets.items():
            ee_id = self.kinematics.ee_frame_ids[name]
            cur = base_inv * data.oMf[ee_id]
            e_p = target.position - cur.translation
            # Geodesic rotation vector in base_frame: R_target = exp([e_r]_x) @ R_cur
            e_r = pin.log3(target.rotation @ cur.rotation.T)

            p_norm = float(np.linalg.norm(e_p))
            r_norm = float(np.linalg.norm(e_r))
            pos_errs[name] = p_norm
            ori_errs[name] = r_norm
            task_cost += cfg.pos_weight * (p_norm * p_norm) + cfg.ori_weight * (r_norm * r_norm)

            if cfg.pos_weight > 0.0:
                residuals.append(w_p_sqrt * e_p)
            if cfg.ori_weight > 0.0:
                residuals.append(w_r_sqrt * e_r)

            if compute_jacobians:
                jac_world = np.asarray(
                    pin.getFrameJacobian(
                        self.kinematics.model, data, ee_id, pin.LOCAL_WORLD_ALIGNED
                    ),
                    dtype=float,
                )
                if cfg.pos_weight > 0.0:
                    jac_blocks.append(w_p_sqrt * (r_base_from_world @ jac_world[:3, v_indices]))
                if cfg.ori_weight > 0.0:
                    jac_blocks.append(w_r_sqrt * (r_base_from_world @ jac_world[3:, v_indices]))

        r_vec = np.concatenate(residuals)
        j_mat = np.vstack(jac_blocks) if compute_jacobians else None
        return r_vec, j_mat, pos_errs, ori_errs, task_cost

    def _run_lm_attempt(
        self,
        group_targets: Mapping[str, Pose],
        q_seed: np.ndarray,
        q_anchor: np.ndarray,
        q_indices: np.ndarray,
        v_indices: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        max_iter: int,
        pos_tol: float,
        ori_tol: float,
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        data = self.kinematics.get_data()
        q = q_seed.copy()
        q_nom_sub = self.kinematics.nominal_q[q_indices]
        q_anc_sub = q_anchor[q_indices]
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        n = len(q_indices)

        lam = cfg.damping_init
        r_vec, j_mat, pos_errs, ori_errs, cost = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=True, v_indices=v_indices
        )
        assert j_mat is not None

        def _within_tol(pe: dict[str, float], oe: dict[str, float]) -> bool:
            p_ok = cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol
            o_ok = cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
            return p_ok and o_ok

        if _within_tol(pos_errs, ori_errs):
            return q, 0, True, pos_errs, ori_errs, cost

        eye_n = np.eye(n, dtype=float)
        iters = 0
        for iters in range(1, max_iter + 1):
            jt_j = j_mat.T @ j_mat
            jt_r = j_mat.T @ r_vec

            # Secondary posture + smoothness step projected into the task nullspace
            # so redundant DOFs stay comfortable without biasing primary pose accuracy.
            sec_grad = (
                cfg.posture_weight * (q_nom_sub - q[q_indices])
                + cfg.smooth_weight * (q_anc_sub - q[q_indices])
            )

            accepted = False
            while lam <= cfg.damping_max:
                h_mat = jt_j + lam * eye_n
                try:
                    dq_task = np.linalg.solve(h_mat, jt_r)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue

                # Active-set re-solve when variables are pinned against bounds and pushing outward.
                q_sub = q[q_indices]
                blocked = ((q_sub <= low_sub + 1e-9) & (dq_task < 0.0)) | (
                    (q_sub >= high_sub - 1e-9) & (dq_task > 0.0)
                )
                if np.any(blocked) and not np.all(blocked):
                    free = ~blocked
                    h_free = h_mat[np.ix_(free, free)]
                    try:
                        dq_free = np.linalg.solve(h_free, jt_r[free])
                        dq_task = np.zeros(n, dtype=float)
                        dq_task[free] = dq_free
                    except np.linalg.LinAlgError:
                        pass

                # Compute nullspace-projected secondary motion (active only for redundant chains).
                dq = dq_task
                if (cfg.posture_weight > 0.0 or cfg.smooth_weight > 0.0) and n > j_mat.shape[0]:
                    try:
                        j_pinv_j = np.linalg.solve(h_mat, jt_j)
                        null_step = (eye_n - j_pinv_j) @ sec_grad
                        step_norm = float(np.linalg.norm(null_step))
                        if step_norm > 0.2:
                            null_step *= 0.2 / step_norm
                        dq_with_null = dq_task + null_step
                        q_trial = q.copy()
                        q_trial[q_indices] = np.clip(q_sub + dq_with_null, low_sub, high_sub)
                        _, _, pe_t, oe_t, cost_t = self._eval_group_errors(
                            q_trial, group_targets, data, compute_jacobians=False, v_indices=v_indices
                        )
                        if cost_t < cost:
                            q = q_trial
                            cost = cost_t
                            pos_errs, ori_errs = pe_t, oe_t
                            lam = max(cfg.damping_min, lam * 0.35)
                            accepted = True
                            break
                    except np.linalg.LinAlgError:
                        pass

                q_trial = q.copy()
                q_trial[q_indices] = np.clip(q_sub + dq, low_sub, high_sub)
                step_delta = float(np.linalg.norm(q_trial[q_indices] - q_sub))
                if step_delta < 1e-12:
                    break

                _, _, pe_t, oe_t, cost_t = self._eval_group_errors(
                    q_trial, group_targets, data, compute_jacobians=False, v_indices=v_indices
                )
                if cost_t < cost:
                    q = q_trial
                    cost = cost_t
                    pos_errs, ori_errs = pe_t, oe_t
                    lam = max(cfg.damping_min, lam * 0.35)
                    accepted = True
                    break

                lam *= 5.0

            if not accepted:
                break

            if _within_tol(pos_errs, ori_errs):
                return q, iters, True, pos_errs, ori_errs, cost

            r_vec, j_mat, pos_errs, ori_errs, cost = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices
            )
            assert j_mat is not None

        return q, iters, _within_tol(pos_errs, ori_errs), pos_errs, ori_errs, cost

    def _solve_group_lm(
        self,
        group_targets: Mapping[str, Pose],
        q_base: np.ndarray,
        q_anchor: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        max_iter: int,
        pos_tol: float,
        ori_tol: float,
        max_restarts: int,
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], str]:
        q_indices, v_indices = self._group_joint_indices(tuple(group_targets.keys()))

        seeds: list[np.ndarray] = [q_base.copy()]
        if max_restarts > 0:
            # Deterministic restart seeds: nominal posture, limit midpoint, then seeded samples.
            nom_seed = q_base.copy()
            nom_seed[q_indices] = np.clip(
                self.kinematics.nominal_q[q_indices], low[q_indices], high[q_indices]
            )
            seeds.append(nom_seed)

            mid_seed = q_base.copy()
            mid_seed[q_indices] = 0.5 * (low[q_indices] + high[q_indices])
            seeds.append(mid_seed)

            rng = np.random.default_rng(42)
            span = high[q_indices] - low[q_indices]
            for _ in range(max(0, max_restarts - 2)):
                rnd = q_base.copy()
                rnd[q_indices] = low[q_indices] + rng.uniform(0.15, 0.85, size=len(q_indices)) * span
                seeds.append(rnd)
            seeds = seeds[: max_restarts + 1]

        best_q = q_base.copy()
        best_pos: dict[str, float] = {}
        best_ori: dict[str, float] = {}
        best_cost = float("inf")
        total_iters = 0

        for seed in seeds:
            q_cand, iters, ok, pe, oe, cost = self._run_lm_attempt(
                group_targets,
                seed,
                q_anchor,
                q_indices,
                v_indices,
                low,
                high,
                max_iter=max_iter,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
            )
            total_iters += iters
            if cost < best_cost:
                best_q, best_pos, best_ori, best_cost = q_cand, pe, oe, cost
            if ok:
                return q_cand, total_iters, True, pe, oe, "converged"

        return (
            best_q,
            total_iters,
            False,
            best_pos,
            best_ori,
            (
                f"did not meet tolerance (pos_err={max(best_pos.values(), default=0.0):.4g}m, "
                f"ori_err={max(best_ori.values(), default=0.0):.4g}rad)"
            ),
        )

    # ------------------------------------------------------------------
    # Optional CasADi + IPOPT backend with singularity-free Frobenius cost
    # ------------------------------------------------------------------

    def _cache_dir(self) -> Path:
        if self.ik_config.cache_dir is not None:
            return self.ik_config.cache_dir
        return Path(__file__).resolve().parent / ".casadi_cache"

    def _so_path_for_group(self, group: tuple[str, ...]) -> Path:
        cfg = self.ik_config
        fp = self.kinematics.config_fingerprint()
        tag = f"{fp}_{'_'.join(group)}_pw{cfg.pos_weight:g}_ow{cfg.ori_weight:g}"
        return self._cache_dir() / f"ik_solver_{tag}.so"

    def _init_casadi_backends(self) -> None:
        try:
            import casadi  # noqa: F401
            from pinocchio import casadi as cpin  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "CasADi backend requires 'casadi' and Pinocchio with CasADi support. "
                "Use PositionIKConfig(backend='lm') for the fast pure-Pinocchio solver."
            ) from exc

        for group in self.kinematics.ee_groups:
            so_path = self._so_path_for_group(group)
            if self.ik_config.use_so and so_path.is_file():
                import casadi

                logger.info("Loading cached CasADi solver from %s", so_path)
                self._casadi_solvers[group] = casadi.external(f"ik_{'_'.join(group)}", str(so_path))
            else:
                self._casadi_solvers[group] = self._build_casadi_group_solver(group)

    def _build_casadi_group_solver(self, group: tuple[str, ...]) -> Any:
        import casadi
        from pinocchio import casadi as cpin

        cfg = self.ik_config
        cmodel = cpin.Model(self.kinematics.model)
        cdata = cmodel.createData()
        nq = self.kinematics.nq

        q = casadi.SX.sym("q", nq)
        q_init = casadi.SX.sym("q_init", nq)
        q_nom = casadi.DM(self.kinematics.nominal_q)

        cpin.forwardKinematics(cmodel, cdata, q)
        cpin.updateFramePlacement(cmodel, cdata, self.kinematics.base_frame_id)
        base_inv = cdata.oMf[self.kinematics.base_frame_id].inverse()

        target_syms: list[Any] = []
        param_parts: list[Any] = []
        cost = (
            cfg.posture_weight * casadi.sumsqr(q - q_nom)
            + cfg.smooth_weight * casadi.sumsqr(q - q_init)
        )

        for name in group:
            ee_id = self.kinematics.ee_frame_ids[name]
            cpin.updateFramePlacement(cmodel, cdata, ee_id)
            t_pos = casadi.SX.sym(f"{name}_pos", 3)
            t_rot = casadi.SX.sym(f"{name}_rot", 3, 3)
            target_syms.extend((t_pos, t_rot))
            param_parts.extend((t_pos, casadi.vec(t_rot)))

            cur = base_inv * cdata.oMf[ee_id]
            e_p = cur.translation - t_pos
            # Smooth Frobenius rotation error on SO(3): 0.5 * ||R - R_t||_F^2 (no log3 singularity at pi).
            e_r_frob = cur.rotation - t_rot
            cost += cfg.pos_weight * casadi.sumsqr(e_p) + 0.5 * cfg.ori_weight * casadi.sumsqr(e_r_frob)

        param_parts.append(q_init)
        p_vec = casadi.vertcat(*param_parts)
        nlp = {"x": q, "f": cost, "p": p_vec}

        opts: dict[str, Any] = {
            "ipopt": {
                "print_level": 0,
                "max_iter": min(cfg.max_iterations, 60),
                "tol": 1e-5,
                "acceptable_tol": 1e-4,
                "linear_solver": "mumps",
            },
            "print_time": False,
            "expand": True,
            "jit": cfg.jit,
            "compiler": "shell",
            "jit_options": {"flags": ["-O3"], "verbose": False},
        }
        solver = casadi.nlpsol(f"nlp_{'_'.join(group)}", "ipopt", nlp, opts)
        res = solver(
            x0=q_init,
            p=p_vec,
            lbx=self.kinematics.lower_limits,
            ubx=self.kinematics.upper_limits,
        )
        return casadi.Function(f"ik_{'_'.join(group)}", [*target_syms, q_init], [res["x"]])

    def export_so(
        self,
        *,
        output_dir: str | Path | None = None,
        conda_prefix: str | Path | None = None,
    ) -> dict[tuple[str, ...], Path]:
        """Compile CasADi group solvers to config-hashed shared libraries using subprocess."""
        if self.ik_config.backend != "casadi":
            raise RuntimeError("export_so is only applicable when PositionIKConfig(backend='casadi')")
        import casadi

        cache_dir = self._cache_dir() if output_dir is None else Path(output_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        casadi_dir = Path(casadi.__file__).resolve().parent
        prefix = Path(conda_prefix) if conda_prefix is not None else (
            Path(os.environ["CONDA_PREFIX"]) if "CONDA_PREFIX" in os.environ else None
        )

        exported: dict[tuple[str, ...], Path] = {}
        for group, func in self._casadi_solvers.items():
            so_path = cache_dir / self._so_path_for_group(group).name
            c_path = so_path.with_suffix(".c")

            cg = casadi.CodeGenerator(c_path.name)
            cg.add(func.expand())
            cg.generate(str(cache_dir) + os.sep)

            cmd = [
                "gcc",
                "-fPIC",
                "-shared",
                "-O3",
                str(c_path),
                "-Dcasadi_inf=INFINITY",
                "-o",
                str(so_path),
                f"-I{casadi_dir / 'include'}",
                f"-L{casadi_dir}",
            ]
            rpaths = [str(casadi_dir)]
            if prefix is not None:
                cmd.extend([f"-I{prefix / 'include'}", f"-L{prefix / 'lib'}"])
                rpaths.append(str(prefix / "lib"))
            cmd.append(f"-Wl,-rpath,{':'.join(rpaths)}")
            cmd.extend(["-lcasadi", "-lipopt", "-lstdc++", "-lm"])

            logger.info("Compiling CasADi shared solver: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
            exported[group] = so_path
        return exported

    def _solve_group_casadi(
        self,
        group: tuple[str, ...],
        group_targets: Mapping[str, Pose],
        q_base: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        pos_tol: float,
        ori_tol: float,
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], str]:
        if set(group_targets.keys()) != set(group):
            # Fall back to LM if caller only passed a subset of a coupled group.
            return self._solve_group_lm(
                group_targets,
                q_base,
                q_base,
                low,
                high,
                max_iter=self.ik_config.max_iterations,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
                max_restarts=self.ik_config.max_restarts,
            )

        func = self._casadi_solvers[group]
        args: list[Any] = []
        for name in group:
            pose = group_targets[name]
            args.extend((pose.position, pose.rotation))
        args.append(q_base)

        try:
            sol_q = np.asarray(func(*args), dtype=float).reshape(-1)
        except Exception as exc:
            return q_base.copy(), 1, False, {}, {}, f"CasADi solve failed: {exc}"

        if sol_q.shape != (self.nq,) or not np.isfinite(sol_q).all():
            return q_base.copy(), 1, False, {}, {}, "CasADi returned non-finite solution"

        sol_q = np.clip(sol_q, low, high)
        q_indices, v_indices = self._group_joint_indices(group)
        data = self.kinematics.get_data()
        _, _, pos_errs, ori_errs, _ = self._eval_group_errors(
            sol_q, group_targets, data, compute_jacobians=False, v_indices=v_indices
        )
        ok = (
            (self.ik_config.pos_weight == 0.0 or max(pos_errs.values()) < pos_tol)
            and (self.ik_config.ori_weight == 0.0 or max(ori_errs.values()) < ori_tol)
        )
        q_out = q_base.copy()
        q_out[q_indices] = sol_q[q_indices]
        msg = "converged" if ok else "CasADi solution did not meet tolerance"
        return q_out, 1, ok, pos_errs, ori_errs, msg
