"use strict";
const $ = id => document.getElementById(id);
const angleLabel = a => (a > 0 ? "+" : "") + a + "°";
const buttons = (id, key, value) => {
  for (const el of $(id).querySelectorAll("button")) el.setAttribute("aria-pressed", el.dataset[key] === String(value));
};
let split = document.querySelector("[data-split]").dataset.split;
function draw() {
  const metric = $("metric").value;
  buttons("splits", "split", split);
  for (const el of document.querySelectorAll("[data-group]")) el.hidden = el.dataset.group !== split;
  const rows = reports.filter(r => r.split === split && r.angle_deg !== null);
  const rate = ["completed", "held"].includes(metric);
  const scale = rate ? 1 : Math.max(1e-9, ...rows.map(r => Math.abs(r[metric])));
  const angles = [...new Set(rows.map(r => r.angle_deg))].sort((a,b) => a-b);
  $("grid").replaceChildren();
  for (const a of angles) {
    const row = $("grid").insertRow();
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = angleLabel(a);
    row.append(th);
    for (const r of rows.filter(t => t.angle_deg === a)) {
      const cell = row.insertCell();
      cell.className = r.model;
      const x = rate ? r[metric]/r.n : r[metric];
      const bar = document.createElement("span");
      bar.style.width = (96*Math.abs(x)/scale) + "%";
      const value = document.createElement("b");
      value.textContent = rate ? Math.round(100*x) + "% · " + r[metric] + "/" + r.n :
        x.toFixed(metric === "normal_impulse_Ns" ? 4 : metric === "contact_s" ? 3 : 2);
      cell.append(bar, value);
    }
  }
  $("meaning").textContent = rate ? "每格列出比例與成功次數。色條滿格代表 100%。" :
    "每格是該起點的回合平均，包含失敗和零受載。色條按本表最大絕對值等比例顯示。";
}
$("splits").addEventListener("click", e => {
  if (e.target.dataset.split) { split = e.target.dataset.split; draw(); }
});
$("metric").addEventListener("change", draw);
draw();
if ($("player")) {
  const video = $("player");
  const speed = () => { video.playbackRate = Number($("speed").value); };
  function show(a) {
    buttons("clips", "angle", a);
    $("angle").textContent = angleLabel(a);
    const code = a === 0 ? "000" : (a < 0 ? "neg" : "pos") + Math.abs(a);
    const file = "videos/angle_" + code + ".mp4";
    if (video.getAttribute("src") !== file) {
      video.removeAttribute("poster");
      video.src = file;
      video.load();
    }
    $("outcome").replaceChildren();
    for (const t of nominal.filter(r => r.angle_deg === a)) {
      const box = document.createElement("article");
      box.className = t.model;
      const heading = document.createElement("div");
      heading.className = "row";
      const title = document.createElement("b");
      title.textContent = names[t.model];
      const score = document.createElement("small");
      score.textContent = t.confirmation_5mm === null ? "未完成" :
        "第 " + t.confirmation_5mm + " 拍完成" + (t.held_5mm ? " · 保持" : " · 失守");
      const values = document.createElement("p");
      for (const text of [t.error_mm.toFixed(2) + " mm", t.peak_N.toFixed(2) + " N"]) {
        const value = document.createElement("span");
        value.textContent = text;
        values.append(value);
      }
      heading.append(title, score);
      box.append(heading, values);
      $("outcome").append(box);
    }
  }
  $("clips").addEventListener("click", e => {
    if (e.target.dataset.angle !== undefined) show(Number(e.target.dataset.angle));
  });
  $("speed").addEventListener("change", speed);
  video.addEventListener("loadedmetadata", speed);
  show(55);
}
