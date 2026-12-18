"""Generate a standalone local viewer from two synthetic TY2 counterexamples."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .collision import CollisionChecker
from .collision_eval import CLEARANCE, _segments, counterexamples
from .refine import URDF

STEPS = 40


def cases():
    checker = CollisionChecker()
    joints = {j.get("name"): j for j in ET.parse(URDF).findall("joint")}
    result = []
    for name, start, end in counterexamples():
        if not name.endswith("_quarter"):
            continue
        path = np.linspace(start, end, STEPS + 1)
        shapes = _segments(joints, np.column_stack((path, np.zeros((len(path), 4)))))
        names = list(shapes)
        frames = []
        for i, q in enumerate(path):
            report = checker.check(q)
            hit = report.arm_arm if name.startswith("arm_arm") else report.arm_torso
            points = [np.rint(1000 * np.r_[a[i], a[i] + axis[i]]).astype(int).tolist()
                      for a, axis, _ in shapes.values()]
            frames.append([round(1000 * hit.distance_m, 3),
                           [names.index(key) for key in hit.geometries], points])
        result.append(dict(frames=frames, radii=[round(v[2] * 1000) for v in shapes.values()],
                           groups=[0 if key.startswith("waist") else 1 if
                                   "_l_link" in key or key.startswith("left") else 2
                                   for key in names]))
    return result


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>天轶 TY2 · 自碰撞路径复核</title>
<style>
*{box-sizing:border-box}body{background:#edf2f4;color:#173443;font:15px/1.65 'Microsoft YaHei',sans-serif;margin:0 auto;max-width:1060px;padding:4vw 20px}
header,footer{padding:0 6px}h1{font-size:clamp(24px,4vw,34px);margin:4px 0 10px}p{margin:8px 0}
small,footer{color:#546d78}small{letter-spacing:2px}button{border:1px solid #cfdee1;background:white;color:inherit;cursor:pointer;font:inherit;border-radius:8px;padding:8px 14px;margin:4px}
button[aria-pressed=true]{background:#153d4b;color:white;border-color:#153d4b}main{display:grid;grid-template-columns:47% 53%;background:white;border-radius:20px;overflow:hidden;margin:14px 0 20px}
section,aside{padding:22px}aside{background:#112f3c;color:#e4f3f5;text-align:center}
canvas{width:100%;display:block}input{width:100%;accent-color:#097c74}label{display:flex;justify-content:space-between;align-items:center}
#distance{font:bold 32px/1.5 Consolas,monospace}#plot{margin:14px 0}#tag{font-weight:bold}a{color:#09665e}
@media(max-width:720px){main{grid-template-columns:auto}body{padding:16px 10px}aside,section{padding:14px}}
</style>
<header><small>TY2　 /　离线仿真　 /　近似几何</small>
<h1>起点和终点都有间隙，途中会相撞吗？</h1>
<p>拖动行程滑块查看两个合成反例。两条路径在 0%、50%、100% 都高于预警线，在 25% 处发生模型重叠。</p>
<button id="arms">双臂交叉</button><button id="body">手臂贴近躯干</button></header>
<main><aside><canvas id="view" width="840" height="680" aria-label="当前姿态的胶囊投影"></canvas>
<p>浅蓝为左臂，绿色为右臂。高亮当前最近的一对部位。</p>
<label>视角<input id="yaw" style="width:68%" type="range" min="-180" max="180" value="32" aria-label="绕垂直轴旋转视角"></label></aside>
<section><label><b id="kind"></b><span id="tag"></span></label>
<div id="distance"></div>
<canvas id="plot" width="930" height="380" aria-label="有符号间隙随路径进度的变化"></canvas>
<label for="progress">关节直线插值行程 <b id="pct"></b></label>
<input id="progress" type="range" min="0" max="40" value="10">
<div id="ticks"></div>
<p>负值表示胶囊重叠。图中 20 mm 为仿真预警线。投影有遮挡，间隙由三维模型计算。</p></section></main>
<footer>仅展示合成姿态，未使用真机关节轨迹。每隔 2.5% 展示一个样本，实际路径检查使用自适应细分。<a href="SHADOW.md">验证说明</a></footer>
<script>
const cases=__CASES__, limit=__LIMIT__, el=id=>document.getElementById(id);
let mode=0;
function draw(){
 const d=cases[mode],i=Number(el("progress").value),[gap,pair,points]=d.frames[i];
 const color=gap<=0?"#b43439":gap<=limit?"#925a00":"#097c74";
 el("kind").textContent=mode?"手臂与躯干的最小间隙":"双臂间的最小间隙";
 el("distance").textContent=gap.toFixed(1)+" mm";
 el("tag").textContent=gap<=0?"模型重叠":gap<=limit?"预警区":"高于预警线";
 el("tag").style.color=el("distance").style.color=color;
 el("pct").textContent=(i*2.5)+"%";
 const v=el("view").getContext("2d"),a=Number(el("yaw").value)*Math.PI/180;
 const c=Math.cos(a),s=Math.sin(a),scale=mode ? .62 : .84;
 function project([x,y,z]){
   x-=mode?70:165;y+=mode?150:0;z-=mode?950:1010;
   const depth=c*x+s*y;
   return [420+scale*(c*y-s*x),340+scale*(.29*depth-.957*z),depth*.957+.29*z];
 }
 v.clearRect(0,0,840,680);v.lineCap="round";
 const shapes=points.map((p,k)=>[project(p),project(p.slice(3)),k]);
 shapes.sort(([a,b],[c,d])=>a[2]+b[2]-c[2]-d[2]);
 function capsule([p,q,k],color,width){
   v.beginPath();v.moveTo(p[0],p[1]);v.lineTo(q[0],q[1]);v.strokeStyle=color;v.lineWidth=width;v.stroke();
 }
 for(const item of shapes){
   const k=item[2],width=2*d.radii[k]*scale;
   capsule(item,"#112f3c",width+3);
   capsule(item,["#527384","#90ccf4","#49cead"][d.groups[k]],width);
 }
 for(const item of shapes.filter(x=>pair.includes(x[2]))){
   capsule(item,gap<=0?"#fa756cba":"#ffcf68ae",2*d.radii[item[2]]*scale);
   capsule(item,"white",4);
 }
 const g=el("plot").getContext("2d"),X=i=>105+19.6*i,Y=n=>180-n*.88;
 g.clearRect(0,0,930,380);g.font="24px sans-serif";g.textAlign="right";
 g.fillStyle="#fdf0ef";g.fillRect(105,Y(0),784,318-Y(0));
 g.fillStyle="#fff5d9";g.fillRect(105,Y(limit),784,Y(0)-Y(limit));
 for(const val of [150,100,limit,0,-100]){
   g.fillStyle="#4d6570";g.fillText(val,89,Y(val)+(val===0?17:0));
   g.beginPath();g.moveTo(105,Y(val));g.lineTo(889,Y(val));g.lineWidth=2;
   g.strokeStyle=val===limit?"#cd9022":"#c5d4d9";g.stroke();
 }
 g.textAlign="center";for(let k=0;k<=40;k+=10)g.fillText(k*2.5+"%",X(k),360);
 g.beginPath();d.frames.forEach(([y],k)=>g.lineTo(X(k),Y(y)));
 g.lineWidth=6;g.strokeStyle="#174a5c";g.stroke();
 g.beginPath();g.moveTo(X(i),16);g.lineTo(X(i),318);g.strokeStyle=color;g.lineWidth=3;g.stroke();
 g.beginPath();g.arc(X(i),Y(gap),10,0,2*Math.PI);g.fillStyle=color;g.fill();
}
function select(index){
 mode=index;el("arms").setAttribute("aria-pressed",mode===0);el("body").setAttribute("aria-pressed",mode===1);
 el("progress").value=10;el("yaw").value=mode?66:32;draw();
}
for(let k=0;k<=40;k+=10){const b=document.createElement("button");b.textContent=k*2.5+"%";b.onclick=()=>{el("progress").value=k;draw()};el("ticks").appendChild(b)}
el("arms").onclick=()=>select(0);el("body").onclick=()=>select(1);
el("yaw").oninput=el("progress").oninput=draw;select(0);
</script></html>
"""


if __name__ == "__main__":
    html = PAGE.replace("__CASES__", json.dumps(cases(), separators=(",", ":")))
    output = Path("evidence/clearance.html")
    output.write_text(html.replace("__LIMIT__", str(1000 * CLEARANCE)), encoding="utf-8")
