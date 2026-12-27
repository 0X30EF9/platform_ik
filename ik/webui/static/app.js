"use strict";

(function () {
  const state = {
    robot: null,
    q: [],
    jointVelocities: {},
    jointDeltas: {},
    eePoses: {},
    skeleton: null,
    controlMode: "position",
    taskMode: "pose",
    velInputMode: "pose",
    activeEe: null,
    targets: {},
    twists: {},
    waypoints: [],
    trajectory: null,
    trajIdx: 0,
    trajPlaying: false,
    trajRaf: null,
    trajLastTs: 0,
    runningLoop: false,
    fkInFlight: false,
    fkPendingQ: null,
  };

  const cam = {
    az: Math.PI / 4,
    el: (28 * Math.PI) / 180,
    dist: 1.8,
    center: [0, 0, 0.35],
    dragging: false,
    panning: false,
    lastX: 0,
    lastY: 0,
  };

  const el = {
    robotSelect: document.getElementById("robot-select"),
    pathInput: document.getElementById("path-input"),
    loadPathBtn: document.getElementById("load-path-btn"),
    controlSelect: document.getElementById("control-select"),
    taskSelect: document.getElementById("task-select"),
    metaDof: document.getElementById("meta-dof"),
    metaBase: document.getElementById("meta-base"),
    eeTabs: document.getElementById("ee-tabs"),
    syncEeBtn: document.getElementById("sync-ee-btn"),
    targetSecTitle: document.getElementById("target-sec-title"),
    velInputToggle: document.getElementById("vel-input-toggle"),
    velModePose: document.getElementById("vel-mode-pose"),
    velModeTwist: document.getElementById("vel-mode-twist"),
    poseInputs: document.getElementById("pose-inputs"),
    twistInputs: document.getElementById("twist-inputs"),
    twistFrameSelect: document.getElementById("twist-frame-select"),
    dtRow: document.getElementById("dt-row"),
    inpDt: document.getElementById("inp-dt"),
    inpX: document.getElementById("inp-x"),
    inpY: document.getElementById("inp-y"),
    inpZ: document.getElementById("inp-z"),
    inpRx: document.getElementById("inp-rx"),
    inpRy: document.getElementById("inp-ry"),
    inpRz: document.getElementById("inp-rz"),
    inpVx: document.getElementById("inp-vx"),
    inpVy: document.getElementById("inp-vy"),
    inpVz: document.getElementById("inp-vz"),
    inpWx: document.getElementById("inp-wx"),
    inpWy: document.getElementById("inp-wy"),
    inpWz: document.getElementById("inp-wz"),
    solveBtn: document.getElementById("solve-btn"),
    runBtn: document.getElementById("run-btn"),
    randomBtn: document.getElementById("random-btn"),
    resetBtn: document.getElementById("reset-btn"),
    trajSec: document.getElementById("traj-sec"),
    trajProfileSelect: document.getElementById("traj-profile-select"),
    trajDt: document.getElementById("traj-dt"),
    wpAddBtn: document.getElementById("wp-add-btn"),
    wpClearBtn: document.getElementById("wp-clear-btn"),
    wpList: document.getElementById("wp-list"),
    trajPlayBtn: document.getElementById("traj-play-btn"),
    trajScrubber: document.getElementById("traj-scrubber"),
    trajTime: document.getElementById("traj-time"),
    outStatus: document.getElementById("out-status"),
    outMs: document.getElementById("out-ms"),
    outIter: document.getElementById("out-iter"),
    outPosErr: document.getElementById("out-pos-err"),
    outOriErr: document.getElementById("out-ori-err"),
    outMargin: document.getElementById("out-margin"),
    outClamp: document.getElementById("out-clamp"),
    outMsg: document.getElementById("out-msg"),
    curX: document.getElementById("cur-x"),
    curY: document.getElementById("cur-y"),
    curZ: document.getElementById("cur-z"),
    curRx: document.getElementById("cur-rx"),
    curRy: document.getElementById("cur-ry"),
    curRz: document.getElementById("cur-rz"),
    jointsCount: document.getElementById("joints-count"),
    jointsList: document.getElementById("joints-list"),
    viewCoords: document.getElementById("view-coords"),
    canvas: document.getElementById("canvas3d"),
  };

  const ctx = el.canvas.getContext("2d");

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "HTTP " + res.status);
    }
    return data;
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "HTTP " + res.status);
    }
    return data;
  }

  function rpyDegToRot(rxDeg, ryDeg, rzDeg) {
    const r = (rxDeg * Math.PI) / 180;
    const p = (ryDeg * Math.PI) / 180;
    const y = (rzDeg * Math.PI) / 180;
    const cr = Math.cos(r), sr = Math.sin(r);
    const cp = Math.cos(p), sp = Math.sin(p);
    const cy = Math.cos(y), sy = Math.sin(y);
    return [
      [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
      [-sp, cp * sr, cp * cr],
    ];
  }

  function cloneTargets(src) {
    const out = {};
    for (const k of Object.keys(src)) {
      const t = src[k];
      out[k] = {
        pos_mm: [t.pos_mm[0], t.pos_mm[1], t.pos_mm[2]],
        rpy_deg: [t.rpy_deg[0], t.rpy_deg[1], t.rpy_deg[2]],
      };
    }
    return out;
  }

  function syncTargetsFromPoses(poses) {
    state.targets = {};
    state.twists = {};
    for (const eeName of Object.keys(poses)) {
      const p = poses[eeName];
      state.targets[eeName] = {
        pos_mm: [p.pos_mm[0], p.pos_mm[1], p.pos_mm[2]],
        rpy_deg: [p.rpy_deg[0], p.rpy_deg[1], p.rpy_deg[2]],
      };
      state.twists[eeName] = {
        linear_mm_s: [0, 0, 0],
        angular_deg_s: [0, 0, 0],
        frame: "base",
      };
    }
  }

  function fmt(val, dec) {
    if (val === null || val === undefined || Number.isNaN(val)) return "-";
    return Number(val).toFixed(dec);
  }

  function stopContinuous() {
    state.runningLoop = false;
    el.runBtn.textContent = "Run";
  }

  function stopTrajPlayback() {
    state.trajPlaying = false;
    if (state.trajRaf !== null) {
      cancelAnimationFrame(state.trajRaf);
      state.trajRaf = null;
    }
    el.trajPlayBtn.textContent = "Play";
  }

  function updateControlModeUI() {
    const m = state.controlMode;
    stopContinuous();
    stopTrajPlayback();

    const isVel = m === "velocity";
    const isDelta = m === "delta_position";
    const isTraj = m === "trajectory";

    el.velInputToggle.classList.toggle("hidden", !isVel);
    el.dtRow.classList.toggle("hidden", !(isVel || isDelta));
    el.runBtn.classList.toggle("hidden", !(isVel || isDelta));
    el.trajSec.classList.toggle("hidden", !isTraj);

    const showTwist = isVel && state.velInputMode === "twist";
    el.poseInputs.classList.toggle("hidden", showTwist);
    el.twistInputs.classList.toggle("hidden", !showTwist);
    el.targetSecTitle.textContent = showTwist ? "Twist" : "Target";

    if (m === "position") {
      el.solveBtn.textContent = "Solve";
    } else if (isVel || isDelta) {
      el.solveBtn.textContent = "Step";
    } else if (isTraj) {
      el.solveBtn.textContent = "Plan";
    }
    render3D();
  }

  function renderEeTabs() {
    el.eeTabs.innerHTML = "";
    if (!state.robot) return;
    for (const ee of state.robot.end_effectors) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ee-tab" + (ee.name === state.activeEe ? " active" : "");
      btn.textContent = ee.name;
      btn.addEventListener("click", () => {
        state.activeEe = ee.name;
        renderEeTabs();
        populateTargetInputs();
        renderWaypointsList();
        updateCurrentEeReadout();
        render3D();
      });
      el.eeTabs.appendChild(btn);
    }
  }

  function populateTargetInputs() {
    const ee = state.activeEe;
    if (!ee || !state.targets[ee]) return;
    const t = state.targets[ee];
    el.inpX.value = fmt(t.pos_mm[0], 2);
    el.inpY.value = fmt(t.pos_mm[1], 2);
    el.inpZ.value = fmt(t.pos_mm[2], 2);
    el.inpRx.value = fmt(t.rpy_deg[0], 2);
    el.inpRy.value = fmt(t.rpy_deg[1], 2);
    el.inpRz.value = fmt(t.rpy_deg[2], 2);

    const tw = state.twists[ee] || { linear_mm_s: [0, 0, 0], angular_deg_s: [0, 0, 0], frame: "base" };
    el.inpVx.value = fmt(tw.linear_mm_s[0], 1);
    el.inpVy.value = fmt(tw.linear_mm_s[1], 1);
    el.inpVz.value = fmt(tw.linear_mm_s[2], 1);
    el.inpWx.value = fmt(tw.angular_deg_s[0], 1);
    el.inpWy.value = fmt(tw.angular_deg_s[1], 1);
    el.inpWz.value = fmt(tw.angular_deg_s[2], 1);
    el.twistFrameSelect.value = tw.frame || "base";
  }

  function readInputsIntoActiveTarget() {
    const ee = state.activeEe;
    if (!ee) return;
    const parseOr = (input, fallback) => {
      const v = parseFloat(input.value);
      return Number.isFinite(v) ? v : fallback;
    };
    const prev = state.targets[ee] || { pos_mm: [0, 0, 0], rpy_deg: [0, 0, 0] };
    state.targets[ee] = {
      pos_mm: [
        parseOr(el.inpX, prev.pos_mm[0]),
        parseOr(el.inpY, prev.pos_mm[1]),
        parseOr(el.inpZ, prev.pos_mm[2]),
      ],
      rpy_deg: [
        parseOr(el.inpRx, prev.rpy_deg[0]),
        parseOr(el.inpRy, prev.rpy_deg[1]),
        parseOr(el.inpRz, prev.rpy_deg[2]),
      ],
    };
    const prevTw = state.twists[ee] || { linear_mm_s: [0, 0, 0], angular_deg_s: [0, 0, 0], frame: "base" };
    state.twists[ee] = {
      linear_mm_s: [
        parseOr(el.inpVx, prevTw.linear_mm_s[0]),
        parseOr(el.inpVy, prevTw.linear_mm_s[1]),
        parseOr(el.inpVz, prevTw.linear_mm_s[2]),
      ],
      angular_deg_s: [
        parseOr(el.inpWx, prevTw.angular_deg_s[0]),
        parseOr(el.inpWy, prevTw.angular_deg_s[1]),
        parseOr(el.inpWz, prevTw.angular_deg_s[2]),
      ],
      frame: el.twistFrameSelect.value || "base",
    };
  }

  function updateCurrentEeReadout() {
    const ee = state.activeEe;
    const p = ee && state.eePoses[ee];
    if (!p) {
      el.curX.textContent = "-";
      el.curY.textContent = "-";
      el.curZ.textContent = "-";
      el.curRx.textContent = "-";
      el.curRy.textContent = "-";
      el.curRz.textContent = "-";
      return;
    }
    el.curX.textContent = fmt(p.pos_mm[0], 2) + " mm";
    el.curY.textContent = fmt(p.pos_mm[1], 2) + " mm";
    el.curZ.textContent = fmt(p.pos_mm[2], 2) + " mm";
    el.curRx.textContent = fmt(p.rpy_deg[0], 2) + " deg";
    el.curRy.textContent = fmt(p.rpy_deg[1], 2) + " deg";
    el.curRz.textContent = fmt(p.rpy_deg[2], 2) + " deg";
  }

  function setReadout(info) {
    el.outStatus.textContent = info.status || "-";
    el.outMs.textContent = info.ms !== null && info.ms !== undefined ? fmt(info.ms, 2) : "-";
    el.outIter.textContent = info.iters !== null && info.iters !== undefined ? String(info.iters) : "-";
    el.outPosErr.textContent = info.posErrMm !== null && info.posErrMm !== undefined ? fmt(info.posErrMm, 3) + " mm" : "-";
    el.outOriErr.textContent = info.oriErrDeg !== null && info.oriErrDeg !== undefined ? fmt(info.oriErrDeg, 3) + " deg" : "-";
    el.outMargin.textContent = info.margin !== null && info.margin !== undefined ? fmt(info.margin, 3) : "-";
    if (info.clamped) {
      el.outClamp.textContent = (info.clampReasons && info.clampReasons.length) ? info.clampReasons.join(",") : "YES";
    } else if (info.status && info.status !== "-") {
      el.outClamp.textContent = "NO";
    } else {
      el.outClamp.textContent = "-";
    }
    el.outMsg.textContent = info.message || "";
  }

  function buildJointSliders() {
    el.jointsList.innerHTML = "";
    if (!state.robot) return;
    const joints = state.robot.joints;
    el.jointsCount.textContent = String(joints.length);

    joints.forEach((j, idx) => {
      const row = document.createElement("div");
      row.className = "joint-row";

      const top = document.createElement("div");
      top.className = "joint-top";

      const nameEl = document.createElement("span");
      nameEl.className = "joint-name";
      nameEl.textContent = j.name;
      nameEl.title = j.name + " (" + j.type + ")";

      const valWrap = document.createElement("span");
      valWrap.className = "joint-val-wrap";

      const rateEl = document.createElement("span");
      rateEl.className = "joint-rate";
      rateEl.id = "jrate-" + idx;

      const valEl = document.createElement("span");
      valEl.className = "joint-val";
      valEl.id = "jval-" + idx;
      valEl.textContent = fmt(state.q[idx], 3);

      const unitEl = document.createElement("span");
      unitEl.className = "unit";
      unitEl.textContent = j.unit;

      valWrap.appendChild(rateEl);
      valWrap.appendChild(valEl);
      valWrap.appendChild(unitEl);
      top.appendChild(nameEl);
      top.appendChild(valWrap);

      const srow = document.createElement("div");
      srow.className = "joint-slider-row";

      const loEl = document.createElement("span");
      loEl.className = "joint-lim";
      loEl.textContent = fmt(j.lower, 2);

      const slider = document.createElement("input");
      slider.type = "range";
      slider.id = "jslider-" + idx;
      slider.min = String(j.lower);
      slider.max = String(j.upper);
      slider.step = j.unit === "m" ? "0.002" : "0.005";
      slider.value = String(state.q[idx]);
      slider.addEventListener("input", () => {
        stopContinuous();
        stopTrajPlayback();
        const v = parseFloat(slider.value);
        state.q[idx] = v;
        valEl.textContent = fmt(v, 3);
        queueFk(state.q.slice());
      });

      const hiEl = document.createElement("span");
      hiEl.className = "joint-lim hi";
      hiEl.textContent = fmt(j.upper, 2);

      srow.appendChild(loEl);
      srow.appendChild(slider);
      srow.appendChild(hiEl);

      row.appendChild(top);
      row.appendChild(srow);
      el.jointsList.appendChild(row);
    });
  }

  function updateJointValuesUI() {
    if (!state.robot) return;
    const joints = state.robot.joints;
    for (let i = 0; i < joints.length; i++) {
      const j = joints[i];
      const slider = document.getElementById("jslider-" + i);
      const valEl = document.getElementById("jval-" + i);
      const rateEl = document.getElementById("jrate-" + i);
      if (slider) slider.value = String(state.q[i]);
      if (valEl) valEl.textContent = fmt(state.q[i], 3);
      if (rateEl) {
        if (state.controlMode === "velocity" && state.jointVelocities && j.name in state.jointVelocities) {
          rateEl.textContent = "v=" + fmt(state.jointVelocities[j.name], 2);
        } else if (state.controlMode === "delta_position" && state.jointDeltas && j.name in state.jointDeltas) {
          rateEl.textContent = "dq=" + fmt(state.jointDeltas[j.name], 3);
        } else {
          rateEl.textContent = "";
        }
      }
    }
  }

  async function queueFk(qVec) {
    if (state.fkInFlight) {
      state.fkPendingQ = qVec;
      return;
    }
    state.fkInFlight = true;
    try {
      const res = await apiPost("/api/fk", { q: qVec });
      state.q = res.q;
      state.eePoses = res.ee_poses;
      state.skeleton = res.skeleton;
      state.jointVelocities = {};
      state.jointDeltas = {};
      updateCurrentEeReadout();
      el.outMargin.textContent = fmt(res.limit_margin, 3);
      render3D();
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    } finally {
      state.fkInFlight = false;
      if (state.fkPendingQ) {
        const nextQ = state.fkPendingQ;
        state.fkPendingQ = null;
        queueFk(nextQ);
      }
    }
  }

  function renderWaypointsList() {
    el.wpList.innerHTML = "";
    if (!state.waypoints.length) return;
    const ee = state.activeEe || (state.robot ? state.robot.end_effectors[0].name : "ee");
    state.waypoints.forEach((wp, idx) => {
      const row = document.createElement("div");
      row.className = "wp-row";

      const num = document.createElement("span");
      num.className = "muted";
      num.textContent = "W" + idx;

      const p = wp[ee] || Object.values(wp)[0];
      const txt = document.createElement("span");
      txt.textContent =
        fmt(p.pos_mm[0], 0) + ", " + fmt(p.pos_mm[1], 0) + ", " + fmt(p.pos_mm[2], 0) + " mm";

      const del = document.createElement("button");
      del.type = "button";
      del.className = "wp-del";
      del.textContent = "x";
      del.addEventListener("click", () => {
        state.waypoints.splice(idx, 1);
        state.trajectory = null;
        resetTrajScrubber();
        renderWaypointsList();
        render3D();
      });

      row.appendChild(num);
      row.appendChild(txt);
      row.appendChild(del);
      el.wpList.appendChild(row);
    });
  }

  function resetTrajScrubber() {
    stopTrajPlayback();
    state.trajIdx = 0;
    el.trajScrubber.min = "0";
    el.trajScrubber.max = "0";
    el.trajScrubber.value = "0";
    el.trajScrubber.disabled = true;
    el.trajTime.textContent = "0.00 / 0.00 s";
  }

  function applyTrajectoryFrame(idx) {
    if (!state.trajectory || !state.trajectory.points || !state.trajectory.points.length) return;
    const pts = state.trajectory.points;
    const clamped = Math.max(0, Math.min(pts.length - 1, idx));
    state.trajIdx = clamped;
    const pt = pts[clamped];
    state.q = pt.q.slice();
    state.eePoses = pt.ee_poses;
    state.skeleton = pt.skeleton;
    el.trajScrubber.value = String(clamped);
    el.trajTime.textContent = fmt(pt.time_s, 2) + " / " + fmt(state.trajectory.duration_s, 2) + " s";
    updateJointValuesUI();
    updateCurrentEeReadout();
    render3D();
  }

  function startTrajPlayback() {
    if (!state.trajectory || !state.trajectory.points || state.trajectory.points.length < 2) return;
    const pts = state.trajectory.points;
    if (state.trajIdx >= pts.length - 1) {
      state.trajIdx = 0;
    }
    state.trajPlaying = true;
    el.trajPlayBtn.textContent = "Stop";
    const startSimT = pts[state.trajIdx].time_s;
    const startWall = performance.now();

    function stepFrame(now) {
      if (!state.trajPlaying || !state.trajectory) return;
      const elapsedS = (now - startWall) / 1000.0;
      const targetT = startSimT + elapsedS;
      let i = state.trajIdx;
      while (i < pts.length - 1 && pts[i].time_s < targetT) {
        i++;
      }
      applyTrajectoryFrame(i);
      if (i >= pts.length - 1) {
        stopTrajPlayback();
        return;
      }
      state.trajRaf = requestAnimationFrame(stepFrame);
    }
    state.trajRaf = requestAnimationFrame(stepFrame);
  }

  function applyLoadedState(data, fitView) {
    state.robot = data.robot;
    state.q = data.q.slice();
    state.eePoses = data.ee_poses;
    state.skeleton = data.skeleton;
    state.jointVelocities = {};
    state.jointDeltas = {};
    state.waypoints = [];
    state.trajectory = null;
    resetTrajScrubber();

    state.taskMode = data.robot.task_mode || data.robot.default_task_mode || "pose";
    el.taskSelect.value = state.taskMode;
    el.metaDof.textContent = String(data.robot.dof);
    el.metaBase.textContent = data.robot.base_frame;

    if (data.robot.source === "builtin") {
      el.robotSelect.value = data.robot.id;
    }

    state.activeEe = data.robot.end_effectors[0].name;
    syncTargetsFromPoses(data.ee_poses);
    renderEeTabs();
    populateTargetInputs();
    buildJointSliders();
    renderWaypointsList();
    updateCurrentEeReadout();
    setReadout({
      status: "-",
      ms: null,
      iters: null,
      posErrMm: null,
      oriErrDeg: null,
      margin: data.limit_margin,
      clamped: false,
      message: data.robot.id,
    });

    if (fitView) {
      fitCamera();
    }
    render3D();
  }

  async function loadRobot(params) {
    stopContinuous();
    stopTrajPlayback();
    try {
      const data = await apiPost("/api/load", params);
      applyLoadedState(data, true);
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    }
  }

  async function doSolveOnce() {
    readInputsIntoActiveTarget();
    const m = state.controlMode;

    if (m === "trajectory") {
      await doPlanTrajectory();
      return null;
    }

    const body = {
      control_mode: m,
      task_mode: state.taskMode,
      q: state.q,
      dt: parseFloat(el.inpDt.value) || 0.02,
    };

    if (m === "velocity" && state.velInputMode === "twist") {
      body.twists = state.twists;
    } else {
      body.targets = state.targets;
    }

    const res = await apiPost("/api/solve", body);
    state.q = res.q.slice();
    state.eePoses = res.ee_poses;
    state.skeleton = res.skeleton;
    state.jointVelocities = res.joint_velocities || {};
    state.jointDeltas = res.joint_deltas || {};

    updateJointValuesUI();
    updateCurrentEeReadout();
    setReadout({
      status: res.status,
      ms: res.solve_time_ms,
      iters: res.iterations,
      posErrMm: res.pos_err_mm,
      oriErrDeg: res.ori_err_deg,
      margin: res.limit_margin,
      clamped: res.clamped,
      clampReasons: res.clamp_reasons,
      message: res.message,
    });
    render3D();
    return res;
  }

  async function doRunContinuous() {
    if (state.runningLoop) {
      stopContinuous();
      return;
    }
    state.runningLoop = true;
    el.runBtn.textContent = "Stop";

    const maxTicks = 400;
    let tick = 0;
    while (state.runningLoop && tick < maxTicks) {
      tick++;
      try {
        const res = await doSolveOnce();
        if (!res || !res.success) {
          break;
        }
        const isPoseDriven = !(state.controlMode === "velocity" && state.velInputMode === "twist");
        if (isPoseDriven && res.pos_err_mm < 0.25 && res.ori_err_deg < 0.25) {
          break;
        }
      } catch (err) {
        setReadout({ status: "FAIL", message: err.message });
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 16));
    }
    stopContinuous();
  }

  async function doPlanTrajectory() {
    readInputsIntoActiveTarget();
    stopTrajPlayback();
    const wps = state.waypoints.length ? state.waypoints : [cloneTargets(state.targets)];
    const dt = parseFloat(el.trajDt.value) || 0.02;
    const profile = el.trajProfileSelect.value || "quintic";

    try {
      const res = await apiPost("/api/trajectory", {
        waypoints: wps,
        q_start: state.q,
        dt: dt,
        profile: profile,
        task_mode: state.taskMode,
      });

      setReadout({
        status: res.status,
        ms: res.solve_time_ms,
        iters: res.iterations,
        posErrMm: res.pos_err_mm,
        oriErrDeg: res.ori_err_deg,
        margin: res.limit_margin,
        clamped: false,
        message: res.message,
      });

      if (res.success && res.points && res.points.length) {
        state.trajectory = res;
        el.trajScrubber.min = "0";
        el.trajScrubber.max = String(res.points.length - 1);
        el.trajScrubber.disabled = false;
        applyTrajectoryFrame(0);
        startTrajPlayback();
      } else {
        state.trajectory = null;
        resetTrajScrubber();
        render3D();
      }
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    }
  }

  async function doRandom() {
    stopContinuous();
    stopTrajPlayback();
    try {
      const res = await apiPost("/api/random", {});
      for (const eeName of Object.keys(res.targets)) {
        const t = res.targets[eeName];
        state.targets[eeName] = {
          pos_mm: [t.pos_mm[0], t.pos_mm[1], t.pos_mm[2]],
          rpy_deg: [t.rpy_deg[0], t.rpy_deg[1], t.rpy_deg[2]],
        };
      }
      populateTargetInputs();
      render3D();
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    }
  }

  async function doReset() {
    stopContinuous();
    stopTrajPlayback();
    try {
      const res = await apiPost("/api/fk", { reset: true });
      state.q = res.q.slice();
      state.eePoses = res.ee_poses;
      state.skeleton = res.skeleton;
      state.jointVelocities = {};
      state.jointDeltas = {};
      state.trajectory = null;
      resetTrajScrubber();
      syncTargetsFromPoses(res.ee_poses);
      populateTargetInputs();
      updateJointValuesUI();
      updateCurrentEeReadout();
      setReadout({
        status: "-",
        ms: null,
        iters: null,
        posErrMm: null,
        oriErrDeg: null,
        margin: res.limit_margin,
        clamped: false,
        message: "reset",
      });
      render3D();
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    }
  }

  // -------------------------------------------------------------------------
  // 3D Wireframe CAD Renderer
  // -------------------------------------------------------------------------

  function fitCamera() {
    if (!state.skeleton || !state.skeleton.bounds) {
      cam.center = [0, 0, 0.35];
      cam.dist = 1.8;
      return;
    }
    const b = state.skeleton.bounds;
    cam.center = [b.center[0], b.center[1], b.center[2]];
    cam.dist = Math.max(0.75, b.radius * 3.1);
  }

  function updateViewLabel() {
    const azDeg = Math.round(((cam.az * 180) / Math.PI) % 360);
    const elDeg = Math.round((cam.el * 180) / Math.PI);
    el.viewCoords.textContent = "Az " + azDeg + "  El " + elDeg + "  D " + cam.dist.toFixed(2) + "m";
  }

  function resizeCanvas() {
    const rect = el.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (el.canvas.width !== w || el.canvas.height !== h) {
      el.canvas.width = w;
      el.canvas.height = h;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: rect.width, h: rect.height };
  }

  function getCameraBasis() {
    const ca = Math.cos(cam.az), sa = Math.sin(cam.az);
    const ce = Math.cos(cam.el), se = Math.sin(cam.el);
    const eye = [
      cam.center[0] + cam.dist * ce * ca,
      cam.center[1] + cam.dist * ce * sa,
      cam.center[2] + cam.dist * se,
    ];
    // Forward from eye to center
    const fwd = [
      -ce * ca,
      -ce * sa,
      -se,
    ];
    // Right = normalize(fwd x worldZ)
    const right = [-sa, ca, 0];
    // Up = right x fwd
    const up = [
      right[1] * fwd[2] - right[2] * fwd[1],
      right[2] * fwd[0] - right[0] * fwd[2],
      right[0] * fwd[1] - right[1] * fwd[0],
    ];
    return { eye, fwd, right, up };
  }

  function makeProjector(w, h) {
    const basis = getCameraBasis();
    const focal = Math.min(w, h) * 1.35;
    const cx = w * 0.5;
    const cy = h * 0.5;

    return function project(p) {
      const dx = p[0] - basis.eye[0];
      const dy = p[1] - basis.eye[1];
      const dz = p[2] - basis.eye[2];
      const z = dx * basis.fwd[0] + dy * basis.fwd[1] + dz * basis.fwd[2];
      if (z <= 0.02) return null;
      const x = dx * basis.right[0] + dy * basis.right[1] + dz * basis.right[2];
      const y = dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2];
      const s = focal / z;
      return { x: cx + x * s, y: cy - y * s, z: z };
    };
  }

  function drawLine3D(proj, a, b, color, width, dash) {
    const pa = proj(a);
    const pb = proj(b);
    if (!pa || !pb) return;
    ctx.beginPath();
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }

  function drawTriad(proj, origin, rot, len, dashed, label) {
    const axes = [
      { idx: 0, color: "#a83838", tag: "X" },
      { idx: 1, color: "#3b764a", tag: "Y" },
      { idx: 2, color: "#2f5d8a", tag: "Z" },
    ];
    const dash = dashed ? [4, 3] : [];
    for (const ax of axes) {
      const tip = [
        origin[0] + rot[0][ax.idx] * len,
        origin[1] + rot[1][ax.idx] * len,
        origin[2] + rot[2][ax.idx] * len,
      ];
      drawLine3D(proj, origin, tip, ax.color, dashed ? 1.25 : 1.75, dash);
      if (!dashed && label === "BASE") {
        const pt = proj(tip);
        if (pt) {
          ctx.fillStyle = ax.color;
          ctx.font = "10px ui-monospace, Menlo, Consolas, monospace";
          ctx.fillText(ax.tag, pt.x + 3, pt.y + 3);
        }
      }
    }
    if (label && label !== "BASE") {
      const po = proj(origin);
      if (po) {
        ctx.fillStyle = dashed ? "#2f5d8a" : "#111315";
        ctx.font = "10px ui-monospace, Menlo, Consolas, monospace";
        ctx.fillText(label, po.x + 6, po.y - 5);
      }
    }
  }

  function drawCrosshair(proj, pos, color, sizePx) {
    const p = proj(pos);
    if (!p) return;
    ctx.beginPath();
    ctx.setLineDash([]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.moveTo(p.x - sizePx, p.y);
    ctx.lineTo(p.x + sizePx, p.y);
    ctx.moveTo(p.x, p.y - sizePx);
    ctx.lineTo(p.x, p.y + sizePx);
    ctx.stroke();
    ctx.strokeRect(p.x - sizePx * 0.6, p.y - sizePx * 0.6, sizePx * 1.2, sizePx * 1.2);
  }

  function render3D() {
    const { w, h } = resizeCanvas();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#f4f5f6";
    ctx.fillRect(0, 0, w, h);

    updateViewLabel();
    const proj = makeProjector(w, h);

    // 1. Z=0 ground grid
    const gridHalf = 1.4;
    const step = 0.2;
    for (let i = -7; i <= 7; i++) {
      const v = i * step;
      const major = i === 0 || i % 5 === 0;
      const col = major ? "#d5d8dc" : "#e5e8ec";
      drawLine3D(proj, [v, -gridHalf, 0], [v, gridHalf, 0], col, major ? 1 : 0.75);
      drawLine3D(proj, [-gridHalf, v, 0], [gridHalf, v, 0], col, major ? 1 : 0.75);
    }

    // 2. Base axes
    drawTriad(proj, [0, 0, 0], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.16, false, "BASE");

    // 3. Trajectory paths and waypoints
    if (state.trajectory && state.trajectory.ee_paths) {
      for (const eeName of Object.keys(state.trajectory.ee_paths)) {
        const pts = state.trajectory.ee_paths[eeName];
        const col = eeName === state.activeEe ? "#2f5d8a" : "#7a828a";
        for (let i = 1; i < pts.length; i++) {
          drawLine3D(proj, pts[i - 1], pts[i], col, 1.25, [3, 2]);
        }
      }
    }

    if (state.controlMode === "trajectory" && state.waypoints.length) {
      for (const wp of state.waypoints) {
        for (const eeName of Object.keys(wp)) {
          const pm = wp[eeName].pos_mm;
          drawCrosshair(proj, [pm[0] / 1000, pm[1] / 1000, pm[2] / 1000], "#5c636a", 4);
        }
      }
    }

    // 4. Pinocchio kinematic segments
    if (state.skeleton) {
      const multiEe = state.robot && state.robot.end_effectors.length > 1;
      for (const seg of state.skeleton.segments) {
        let color = "#111315";
        let width = 2.2;
        if (seg.kind === "tool") {
          color = "#5c636a";
          width = 1.6;
        } else if (multiEe && seg.ee === state.activeEe) {
          color = "#2f5d8a";
          width = 2.6;
        } else if (!multiEe && seg.ee === state.activeEe) {
          color = "#2f5d8a";
          width = 2.4;
        }
        drawLine3D(proj, seg.from, seg.to, color, width);
      }

      // 5. Joint markers (squares for revolute, diamonds for prismatic; never status dots)
      ctx.setLineDash([]);
      for (const j of state.skeleton.joints) {
        const p = proj(j.pos);
        if (!p) continue;
        const isActive = j.ee_chains && j.ee_chains.includes(state.activeEe);
        const stroke = isActive ? "#2f5d8a" : "#111315";
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.4;

        if (j.type === "prismatic") {
          const r = 4.5;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y - r);
          ctx.lineTo(p.x + r, p.y);
          ctx.lineTo(p.x, p.y + r);
          ctx.lineTo(p.x - r, p.y);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.fillRect(p.x - 3, p.y - 3, 6, 6);
          ctx.strokeRect(p.x - 3, p.y - 3, 6, 6);
        }
      }

      // 6. Current EE frames
      const eeFrames = state.skeleton.ee_frames || {};
      for (const eeName of Object.keys(eeFrames)) {
        const f = eeFrames[eeName];
        drawTriad(proj, f.pos, f.rot, 0.085, false, eeName);
      }
    }

    // 7. Target EE frames + error connectors
    const showTargets = !(state.controlMode === "velocity" && state.velInputMode === "twist");
    if (showTargets) {
      for (const eeName of Object.keys(state.targets)) {
        const t = state.targets[eeName];
        const pos = [t.pos_mm[0] / 1000, t.pos_mm[1] / 1000, t.pos_mm[2] / 1000];
        const rot = rpyDegToRot(t.rpy_deg[0], t.rpy_deg[1], t.rpy_deg[2]);
        const isAct = eeName === state.activeEe;
        const label = Object.keys(state.targets).length > 1 ? "TGT:" + eeName : "TGT";

        if (state.eePoses[eeName]) {
          const curP = state.eePoses[eeName].pos;
          const dist = Math.hypot(curP[0] - pos[0], curP[1] - pos[1], curP[2] - pos[2]);
          if (dist > 0.001) {
            drawLine3D(proj, curP, pos, "#5c636a", 1.0, [2, 3]);
          }
        }
        drawCrosshair(proj, pos, isAct ? "#2f5d8a" : "#5c636a", 5);
        drawTriad(proj, pos, rot, 0.10, true, label);
      }
    }

    ctx.setLineDash([]);
  }

  // -------------------------------------------------------------------------
  // Canvas pointer interaction
  // -------------------------------------------------------------------------

  el.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  el.canvas.addEventListener("mousedown", (e) => {
    cam.dragging = true;
    cam.panning = e.button === 2 || e.button === 1 || e.shiftKey;
    cam.lastX = e.clientX;
    cam.lastY = e.clientY;
  });

  window.addEventListener("mousemove", (e) => {
    if (!cam.dragging) return;
    const dx = e.clientX - cam.lastX;
    const dy = e.clientY - cam.lastY;
    cam.lastX = e.clientX;
    cam.lastY = e.clientY;

    if (cam.panning) {
      const basis = getCameraBasis();
      const scale = cam.dist * 0.0014;
      cam.center[0] -= (basis.right[0] * dx - basis.up[0] * dy) * scale;
      cam.center[1] -= (basis.right[1] * dx - basis.up[1] * dy) * scale;
      cam.center[2] -= (basis.right[2] * dx - basis.up[2] * dy) * scale;
    } else {
      cam.az -= dx * 0.008;
      cam.el = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, cam.el + dy * 0.008));
    }
    render3D();
  });

  window.addEventListener("mouseup", () => {
    cam.dragging = false;
    cam.panning = false;
  });

  el.canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0012);
      cam.dist = Math.max(0.25, Math.min(12.0, cam.dist * factor));
      render3D();
    },
    { passive: false }
  );

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = btn.getAttribute("data-view");
      if (v === "iso") {
        cam.az = Math.PI / 4;
        cam.el = (28 * Math.PI) / 180;
      } else if (v === "xy") {
        cam.az = 0;
        cam.el = Math.PI * 0.495;
      } else if (v === "xz") {
        cam.az = -Math.PI / 2;
        cam.el = 0;
      } else if (v === "yz") {
        cam.az = 0;
        cam.el = 0;
      } else if (v === "fit") {
        fitCamera();
      }
      render3D();
    });
  });

  // -------------------------------------------------------------------------
  // Event wiring
  // -------------------------------------------------------------------------

  el.robotSelect.addEventListener("change", () => {
    loadRobot({ robot: el.robotSelect.value });
  });

  el.loadPathBtn.addEventListener("click", () => {
    const p = el.pathInput.value.trim();
    if (p) loadRobot({ path: p });
  });

  el.pathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const p = el.pathInput.value.trim();
      if (p) loadRobot({ path: p });
    }
  });

  el.controlSelect.addEventListener("change", () => {
    state.controlMode = el.controlSelect.value;
    updateControlModeUI();
    updateJointValuesUI();
  });

  el.taskSelect.addEventListener("change", () => {
    state.taskMode = el.taskSelect.value;
  });

  el.velModePose.addEventListener("click", () => {
    state.velInputMode = "pose";
    el.velModePose.classList.add("active");
    el.velModeTwist.classList.remove("active");
    updateControlModeUI();
  });

  el.velModeTwist.addEventListener("click", () => {
    state.velInputMode = "twist";
    el.velModeTwist.classList.add("active");
    el.velModePose.classList.remove("active");
    updateControlModeUI();
  });

  el.syncEeBtn.addEventListener("click", () => {
    const ee = state.activeEe;
    if (!ee || !state.eePoses[ee]) return;
    const p = state.eePoses[ee];
    state.targets[ee] = {
      pos_mm: [p.pos_mm[0], p.pos_mm[1], p.pos_mm[2]],
      rpy_deg: [p.rpy_deg[0], p.rpy_deg[1], p.rpy_deg[2]],
    };
    populateTargetInputs();
    render3D();
  });

  const targetInputEls = [
    el.inpX, el.inpY, el.inpZ, el.inpRx, el.inpRy, el.inpRz,
    el.inpVx, el.inpVy, el.inpVz, el.inpWx, el.inpWy, el.inpWz,
  ];
  targetInputEls.forEach((inp) => {
    inp.addEventListener("input", () => {
      readInputsIntoActiveTarget();
      render3D();
    });
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        doSolveOnce().catch((err) => setReadout({ status: "FAIL", message: err.message }));
      }
    });
  });

  el.twistFrameSelect.addEventListener("change", () => {
    readInputsIntoActiveTarget();
  });

  el.solveBtn.addEventListener("click", () => {
    stopContinuous();
    doSolveOnce().catch((err) => setReadout({ status: "FAIL", message: err.message }));
  });

  el.runBtn.addEventListener("click", () => {
    doRunContinuous();
  });

  el.randomBtn.addEventListener("click", () => {
    doRandom();
  });

  el.resetBtn.addEventListener("click", () => {
    doReset();
  });

  el.wpAddBtn.addEventListener("click", () => {
    readInputsIntoActiveTarget();
    state.waypoints.push(cloneTargets(state.targets));
    renderWaypointsList();
    render3D();
  });

  el.wpClearBtn.addEventListener("click", () => {
    state.waypoints = [];
    state.trajectory = null;
    resetTrajScrubber();
    renderWaypointsList();
    render3D();
  });

  el.trajPlayBtn.addEventListener("click", () => {
    if (state.trajPlaying) {
      stopTrajPlayback();
    } else {
      startTrajPlayback();
    }
  });

  el.trajScrubber.addEventListener("input", () => {
    stopTrajPlayback();
    applyTrajectoryFrame(parseInt(el.trajScrubber.value, 10) || 0);
  });

  const ro = new ResizeObserver(() => render3D());
  ro.observe(el.canvas);

  // -------------------------------------------------------------------------
  // Boot
  // -------------------------------------------------------------------------

  async function init() {
    try {
      const list = await apiGet("/api/robots");
      el.robotSelect.innerHTML = "";
      for (const r of list.robots) {
        const opt = document.createElement("option");
        opt.value = r.name;
        opt.textContent = r.name;
        el.robotSelect.appendChild(opt);
      }
      const fk = await apiPost("/api/fk", {});
      applyLoadedState(fk, true);
      updateControlModeUI();
    } catch (err) {
      setReadout({ status: "FAIL", message: err.message });
    }
  }

  init();
})();
