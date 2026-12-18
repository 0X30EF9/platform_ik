"""Generate a local, standalone comparison from the simulated shoulder experiment."""
import json
from pathlib import Path

import numpy as np

from .active_tracking_eval import right_shoulder
from .collision import CollisionChecker
from .tianxing_ik import TianxingArmIK
from .tracking import BODY, DURATION, HZ, SIDES, TORSO, run


def traces():
    checker = CollisionChecker()
    arms = [TianxingArmIK(side) for side in SIDES]
    body = dict(zip(TORSO, BODY))

    def xyz(q):
        return np.array([a.forward(x, body)[:3, 3] for a, x in zip(arms, np.split(q, 2))])

    frames = DURATION * HZ
    reference = np.array([xyz(right_shoulder(i / HZ)) for i in range(frames + 1)])
    series = []
    for method in ("unguarded", "passive", "active"):
        samples = []
        report = run(initial=right_shoulder(0), trajectory=right_shoulder,
                     active=method == "active", checker=None if method == "unguarded" else checker,
                     on_substep=lambda t, q, *_: samples.append(q))
        steps = len(samples) // frames
        measured = np.array([xyz(q) for q in samples]).reshape(frames, steps, 2, 3)
        gaps = [checker.check(q, BODY).arm_torso.distance_m * 1000 for q in samples]
        expected = (reference[:-1, None] + (np.arange(1, steps + 1) / steps)[None, :, None, None]
                    * np.diff(reference, axis=0)[:, None])
        errors = 1000 * np.linalg.norm(expected - measured, axis=-1).max(axis=2)
        # Cross-check the plot against MuJoCo's TCP frames, not just the display data.
        p95 = float(np.percentile(errors, 95))
        if not np.isclose(report["substep_tracking_mm"]["p95"], p95, atol=1e-6):
            raise ValueError("TCP traces disagree with tracking report")
        grouped = np.column_stack((np.min(np.reshape(gaps, (frames, steps)), axis=1),
                                   errors.max(axis=1)))
        series.append(dict(holds=report["pair_holds"], minimum=min(gaps), p95=p95,
                           data=grouped.round(6).tolist()))
    return series


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>天轶 · 右肩主动避碰</title><style>
*{box-sizing:border-box}body{margin:auto;padding:26px 18px;max-width:1030px;background:#eef3f5;color:#18364a;font:15px/1.6 'Microsoft YaHei',sans-serif}
h1{font-size:clamp(21px,4vw,32px);margin:2px 0}p{margin:6px 0 16px}
main{padding:18px 24px 10px;background:white;border-radius:16px}small,footer{color:#496375}small{letter-spacing:2px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px;border-bottom:1px solid #e4eaec}
td:first-child,th:first-child{text-align:left;font-weight:bold}th{font-size:14px;color:#516e7e}
label{display:flex;align-items:center;gap:16px;margin:18px 0}input{flex:1;min-width:60px;accent-color:#008675}output{font-weight:bold}
canvas{width:100%;display:block}footer{margin-top:12px}b{font-size:15px}
@media(max-width:610px){body{padding:12px 6px;font-size:13px}main{padding:10px 6px}th{font-size:12px}td,th{padding:5px 2px}}
</style><small>TY2　/　MUJOCO　/　6 秒往返</small>
<h1>右上臂靠近躯干时，如何保持末端跟踪？</h1>
<p>三种算法跟随相同双手目标。左手保持原位，右手往返。主动避碰会调整肘部姿态，为右肩留出间隙。</p>
<main><table><thead><tr><th>对照组</th><th>最小间隙<br>mm</th><th>位置误差 P95<br>mm</th><th>双臂保持<br>帧</th><th>所选区间<br>间隙 / 误差 mm</th></tr></thead>
<tbody id="rows"></tbody></table>
<label for="time">查看时刻 <input type="range" id="time" min="1" max="300" value="150"><output id="sec"></output></label>
<b>手臂与躯干最小间隙 · mm</b><canvas width="1700" height="310" id="gap"></canvas>
<b>双臂中较大的末端位置误差 · mm（对数刻度）</b><canvas width="1700" height="310" id="error"></canvas></main>
<footer>每个 20 ms 区间显示 10 个物理步中的最小间隙及最大误差。表中 P95 基于全部 3,000 步。间隙越大越好，误差越小越好。20 mm 为未标定胶囊模型的仿真预警线，未使用真机运动数据。</footer>
<script>
const series=__DATA__, names=["无检查参考","被动检查","主动避碰"], colors=["#64758e","#b04a08","#007466"], el=id=>document.getElementById(id);
const rows=el("rows");
series.forEach((r,i)=>{
 const row=rows.insertRow();row.style.color=colors[i];
 for(const v of [names[i],r.minimum.toFixed(3),r.p95.toFixed(5),r.holds,""])row.insertCell().textContent=v;
});
function plot(k,index){
 const g=el(k?"error":"gap").getContext("2d"),X=i=>118+i*1540/299;
 const Y=y=>k?245-44*(Math.log10(Math.max(y,.0005))+3.3):248-22*(y-15);
 g.clearRect(0,0,1700,310);g.font="26px sans-serif";g.textAlign="right";g.fillStyle="#4c6878";
 if(!k){g.fillStyle="#fff3e6";g.fillRect(118,Y(20),1540,248-Y(20));g.fillStyle="#4c6878"}
 for(const n of k?[.001,.01,.1,1,10]:[16,18,20,22,24]){
  g.fillText(n,100,Y(n)+8);g.strokeStyle=!k&&n===20?"#d37a32":"#ccdade";g.lineWidth=2;
  g.beginPath();g.moveTo(118,Y(n));g.lineTo(1658,Y(n));g.stroke();
 }
 g.textAlign="center";for(let j=0;j<=6;j++)g.fillText(j+"s",118+j*1540/6,290);
 g.beginPath();g.moveTo(X(index),10);g.lineTo(X(index),253);g.strokeStyle="#1b374a";g.stroke();
 series.forEach((r,i)=>{
   g.strokeStyle=colors[i];g.lineWidth=i===2?5:4;g.beginPath();
   r.data.forEach((pair,j)=>g.lineTo(X(j),Y(pair[k])));g.stroke();
   g.beginPath();g.arc(X(index),Y(r.data[index][k]),8,0,Math.PI*2);g.fillStyle=colors[i];g.fill();
 });
}
function update(){
 const n=Number(el("time").value);el("sec").value=(n/50).toFixed(2)+" s";
 series.forEach((r,i)=>{const [g,e]=r.data[n-1];rows.rows[i].cells[4].textContent=g.toFixed(3)+" / "+e.toFixed(5)});
 plot(0,n-1);plot(1,n-1)
}
el("time").oninput=update;update();
</script></html>
"""


if __name__ == "__main__":
    html = HTML.replace("__DATA__", json.dumps(traces(), separators=(",", ":")))
    Path("evidence/active.html").write_text(html, encoding="utf8")
