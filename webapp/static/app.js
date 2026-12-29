const $ = (s) => document.querySelector(s);
const drop = $("#drop"), fileInput = $("#file"), filebar = $("#filebar"),
      fname = $("#fname"), go = $("#go"), err = $("#err"),
      progress = $("#progress"), results = $("#results"), barfill = $("#barfill");
let chosen = null, timer = null;

/* ---- file selection ---- */
drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => fileInput.files[0] && pick(fileInput.files[0]));
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", ev => { const f = ev.dataTransfer.files[0]; if (f) pick(f); });
function pick(f) {
  chosen = f; fname.textContent = f.name;
  filebar.classList.add("show"); err.classList.remove("show"); results.classList.remove("show");
}

/* ---- analyze ---- */
go.addEventListener("click", analyze);
async function analyze() {
  if (!chosen) return;
  go.disabled = true; err.classList.remove("show"); results.classList.remove("show");
  progress.classList.add("show"); runSteps();
  const fd = new FormData(); fd.append("file", chosen);
  try {
    const r = await fetch("/analyze", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Analysis failed");
    finishSteps();
    setTimeout(() => { progress.classList.remove("show"); render(data); }, 450);
  } catch (e) {
    stopSteps(); progress.classList.remove("show");
    err.textContent = e.message; err.classList.add("show");
  } finally { go.disabled = false; }
}

/* ---- faux progress through the real pipeline stages ---- */
const stepEls = () => Array.from(document.querySelectorAll(".step"));
function runSteps() {
  let i = 0; const els = stepEls();
  els.forEach(el => el.classList.remove("active", "done"));
  const widths = [12, 30, 72, 88];
  const advance = () => {
    if (i > 0) els[i - 1].classList.add("done");
    if (i < els.length) {
      els[i].classList.add("active"); barfill.style.width = widths[i] + "%"; i++;
      timer = setTimeout(advance, i === 2 ? 1200 : i === 3 ? 6000 : 700);
    }
  };
  barfill.style.width = "0%"; advance();
}
function finishSteps() {
  clearTimeout(timer);
  stepEls().forEach(el => { el.classList.remove("active"); el.classList.add("done"); });
  barfill.style.width = "100%";
}
function stopSteps() { clearTimeout(timer); }

/* ---- render ---- */
function render(d) {
  const ai = d.prob_ai >= 0.5;
  const pct = Math.round(d.prob_ai * 100);

  const lab = $("#vlabel");
  lab.textContent = d.verdict;
  lab.className = "label " + (ai ? "ai" : "human");
  $("#vsub").textContent = `${pct}% likely AI · ${100 - pct}% likely human · ${d.confidence} confidence`;
  $("#tick").style.left = pct + "%";
  $("#bignum").textContent = pct;
  $("#vfile").textContent = `${d.filename} — analyzed in ${d.elapsed_s}s`;

  const sc = $("#stems"); sc.innerHTML = "";
  d.stems.forEach(s => {
    const w = Math.min(100, Math.round(s.activity * 100));
    sc.insertAdjacentHTML("beforeend", `
      <div class="stem">
        <div class="top"><b>${s.label}</b><span>${w}% active</span></div>
        <div class="track"><i style="width:${w}%"></i></div>
      </div>`);
  });

  const dc = $("#drivers"); dc.innerHTML = "";
  d.drivers.forEach(x => {
    const toAI = x.toward === "AI";
    const closer = Math.abs(x.value - x.ai_mean) < Math.abs(x.value - x.human_mean) ? "AI" : "human";
    dc.insertAdjacentHTML("beforeend", `
      <div class="driver ${toAI ? "ai" : "human"}">
        <div class="dname">${x.label}</div>
        <div class="cmp">leans <b class="${closer === "AI" ? "ai" : "human"}">${closer}</b> on this trait</div>
      </div>`);
  });

  results.classList.add("show");
  results.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---- real research stats from model metadata ---- */
fetch("/health").then(r => r.json()).then(h => {
  if (!h.meta) return;
  $("#kauc").textContent = Number(h.meta.lopo_auc).toFixed(2);
  $("#kcv").textContent = Number(h.meta.cv_auc).toFixed(2);
}).catch(() => {});
