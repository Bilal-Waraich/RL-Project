// Builds ../P59_poster_A0.pptx (A0 portrait). Text stays editable; figures come from figures.py.
const fs = require("fs"), path = require("path"), pptxgen = require("pptxgenjs"), JSZip = require("jszip");
const OUT = path.join(__dirname, "..", "P59_poster_A0.pptx"), FIG = path.join(__dirname, "..", "figures");
const FONT = "Latin Modern Roman";
const THEME = { name: "P59 poster", headFontFace: FONT, bodyFontFace: FONT, colors: {
  dk1: "14171F", lt1: "FFFFFF", dk2: "4B5263", lt2: "F5F7FB", accent1: "0028A5", accent2: "2A78D6", accent3: "1BAF7A",
  accent4: "EB6834", accent5: "4A3AA7", accent6: "E34948", hlink: "0028A5", folHlink: "4A3AA7" } };

// pptxgenjs cannot set theme colors, so write them into the finished file.
async function applyTheme(file, theme) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file)), out = new JSZip();
  for (const [name, f] of Object.entries(zip.files)) {
    if (f.dir) continue;
    if (!/^ppt\/theme\/theme\d+\.xml$/.test(name)) { out.file(name, await f.async("nodebuffer"), { createFolders: false }); continue; }
    let xml = await f.async("string");
    for (const [slot, hex] of Object.entries(theme.colors))
      xml = xml.replace(new RegExp(`<a:${slot}>.*?</a:${slot}>`, "s"), `<a:${slot}><a:srgbClr val="${hex}"/></a:${slot}>`);
    out.file(name, xml, { createFolders: false });
  }
  fs.writeFileSync(file, await out.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

const pres = new pptxgen();
pres.defineLayout({ name: "A0", width: 33.11, height: 46.81 });
pres.layout = "A0";
pres.title = "[Re] The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (Yu et al., NeurIPS 2022)";
pres.author = "Group P59";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

const C = pres.SchemeColor;
const INK = "14171F", MUTED = "4B5263", ACCENT = "0028A5", RULE = "D0D5DF";
const L = 1.25, W = 30.61;

pres.defineSlideMaster({
  title: "POSTER",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: {
      name: "title", type: "title", x: L, y: 0.65, w: 24.4, h: 1.85,
      fontFace: FONT, fontSize: 54, bold: true, color: INK, align: "left", valign: "middle", margin: 0,
      lineSpacingMultiple: 1.14
    }, text: "" } }
  ]
});

const s = pres.addSlide({ masterName: "POSTER" });
s.addText("[Re] The Surprising Effectiveness of PPO in\nCooperative Multi-Agent Games (Yu et al., NeurIPS 2022)", { placeholder: "title" });

let n = 0;
const T = (runs, o) => s.addText(runs, {
  isTextBox: true, margin: 0, fontFace: FONT, fontSize: 31, color: INK,
  valign: "top", align: "left", lineSpacingMultiple: 1.15, objectName: `Text ${++n}`, ...o
});
const vrule = (x, y, h, color = RULE, pt = 1.0) =>
  s.addShape(pres.ShapeType.line, { x, y, w: 0, h, line: { color, pt } });

// Academic LaTeX-style section heading (no horizontal line)
const H = (t, x, y, w, fontSize = 42) => {
  T(t, { x, y, w, h: 0.72, fontSize, bold: true, color: ACCENT, valign: "bottom", objectName: t });
};
const cap = (label, t, x, y, w, h = 1.0) =>
  T([{ text: label + " ", options: { bold: true, italic: true, color: INK } }, { text: t }],
    { x, y, w, h, fontSize: 24, color: MUTED, lineSpacingMultiple: 1.12 });
const pic = (f, x, y, w, h, altText) =>
  s.addImage({ path: path.join(FIG, f + ".png"), x, y, w, h, altText, objectName: "Figure " + f });
const b = (t) => ({ text: t, options: { bold: true } });
const it = (t) => ({ text: t, options: { italic: true } });
const p = (t) => ({ text: t });

// ── Header (academic left-aligned title block + UZH logo on right) ──
T("Reusing Data Too Often Hurts MAPPO on Hard Tasks",
  { x: L, y: 2.52, w: 24.4, h: 0.60, fontSize: 38, italic: true, color: ACCENT, align: "left", valign: "middle" });
T("Matthias Berchtold     Lukas Hasler     Xingrun Quan     Bilal Waraich",
  { x: L, y: 3.20, w: 24.4, h: 0.56, fontSize: 34, bold: true, color: INK, align: "left", valign: "middle" });
const logoW = 5.6, logoH = logoW * 352 / 1024;
pic("uzh-logo", L + W - logoW, 1.20, logoW, logoH, "University of Zurich logo");

// ── Key findings strip (sharp white tiles with crisp blue border only) ──
const ky = 4.42, kh = 2.10, kgap = 0.70, kw = (W - 2 * kgap) / 3;
[
  ["93% of Results Reproduced", "14 of 15 paper settings match within 0.5 return across 3 cooperative MPE tasks (10 seeds each)."],
  ["Excess Updates Harm Return", "On the hard task (Spread), raising updates per rollout from 5 to 60 drops return from −112 to −128."],
  ["KL Early Stopping Fixes It", "Halting updates at KL\u00a0>\u00a00.0078 recovers 15×2 (−131 → −113) while leaving 5×1 unchanged."]
].forEach(([big, small], i) => {
  const x = L + i * (kw + kgap);
  s.addShape(pres.ShapeType.rect, { x, y: ky, w: kw, h: kh, fill: { color: "FFFFFF" }, line: { color: ACCENT, pt: 1.75 }, objectName: "Finding tile " + (i + 1) });
  T(big, { x: x + 0.34, y: ky + 0.14, w: kw - 0.68, h: 0.66, fontSize: 41, bold: true, color: ACCENT, valign: "middle" });
  T(small, { x: x + 0.34, y: ky + 0.86, w: kw - 0.68, h: 1.12, fontSize: 27, color: INK, lineSpacingMultiple: 1.14 });
});

// ── Problem & Experimental Setup ──
let y = 7.16;
H("Problem & Experimental Setup", L, y, W);
const W1L = 14.1, W1R = W - W1L - 0.85, X1R = L + W1L + 0.85;
T([
  p("MAPPO extends PPO to cooperative teams: each agent acts on its local observation while a centralized critic sees the global state. PPO reuses each rollout across multiple gradient steps:")
], { x: L, y: y + 0.88, w: W1L, h: 1.60 });

// Clean LaTeX-style display equation (whitespace only, no rules)
T([it("epochs"), p("  ×  "), it("mini-batches"), p("  =  "), b("gradient updates per rollout")],
  { x: L, y: y + 2.60, w: W1L, h: 0.74, fontSize: 33, color: ACCENT, align: "center", valign: "middle" });

T([
  b("Paper’s advice [1]: "),
  p("at most 10 epochs on hard tasks, 15 on easy ones, and 1 mini-batch. We test all 9 settings ({5, 10, 15} epochs × {1, 2, 4} mini-batches) with the authors’ code on 3 cooperative MPE tasks (10 seeds each), plus competitive Tag.")
], { x: L, y: y + 3.48, w: W1L, h: 2.25 });

// Right side: 4 task sketches + descriptions
const envH = W1R * 830 / 3040;
pic("envs", X1R, y + 0.88, W1R, envH, "Sketches of the four MPE tasks: Spread, Reference, Comm and Tag");
const ew = W1R / 4, ey = y + 0.88 + envH + 0.14;
[
  ["Hard. ", "3 agents cover 3 landmarks without colliding."],
  ["Easy. ", "Each agent knows only the other’s goal."],
  ["Easy. ", "The speaker sees the goal; the listener moves."],
  ["Competitive. ", "3 predators chase 1 faster prey."]
].forEach(([a, t], i) =>
  T([b(a), p(t)], { x: X1R + i * ew + 0.08, y: ey, w: ew - 0.22, h: 1.45, fontSize: 25 })
);

// ── Reproducing Yu et al. (NeurIPS 2022) ──
y = 13.86;
H("Reproducing Yu et al. (NeurIPS 2022)", L, y, W);
T([
  b("14 of 15 paper settings reproduce within 0.5 episode return. "),
  p("On Spread, 5 and 10 epochs beat 15, and splitting into mini-batches degrades return. "),
  b("5 epochs learns slowest but finishes highest"),
  p(", overtaking 10 epochs only after ~15 million environment steps.")
], { x: L, y: y + 0.90, w: W, h: 1.08 });
const reproH = W * 1340 / 6120;
pic("repro", L, y + 2.08, W, reproH, "Learning curves on Spread for ours and the paper, and the difference between our and the paper's final returns for all 15 settings");
cap("Figure 1.", "Curves show mean of 10 seeds (5-point rolling average, 95% CI). Final return is the mean over the last 10% of training. Paper values are digitized from Yu et al. Fig. 6. Labels denote epochs × mini-batches.",
  L, y + 2.20 + reproH, W, 0.70);

// ── Sensitivity Grid  |  Policy Movement & KL Stopping ──
y = 23.84;
const GAP2 = 1.1, HALF = (W - GAP2) / 2, R = L + HALF + GAP2;
const fy34 = y + 3.22, gridH = HALF * 1100 / 2980;
vrule(L + HALF + GAP2 / 2, y + 0.15, 10.05);

H("Only the Hard Task Is Sensitive", L, y, HALF);
T([
  p("On Spread, epochs and mini-batches compound, dropping return from "),
  b("−112.3"), p(" (5×1) to "), b("−127.6"), p(" (15×4). "),
  it("Not in the paper: "),
  p("2 mini-batches do no harm at 5 epochs, but 4 hurt ("),
  it("p"), p(" < 0.001). Easy tasks stay flat.")
], { x: L, y: y + 0.92, w: HALF, h: 2.20 });
pic("grid", L, fy34, HALF, gridH, "Final return for all nine combinations of epochs and mini-batches on Spread, Reference and Comm");
cap("Figure 2.", "Final return (mean ± SD, 10 seeds). Darker shading indicates a larger drop below each task’s best setting. Comm uses ReLU, matching the authors’ script.",
  L, fy34 + gridH + 0.16, HALF, 1.00);

H("Why: Excess Policy Drift per Batch", R, y, HALF);
T([
  p("Co-adapting agents make reused batches stale and break the trust region [2]: larger policy drift predicts lower return ("),
  it("ρ"), p(" = −0.96). "),
  b("KL early stopping [3]: "),
  p("halting updates at KL > 0.0078 recovers 15×2 ("),
  b("−131 → −113"), p(") while leaving 5×1 unchanged.")
], { x: R, y: y + 0.92, w: HALF, h: 2.25 });
pic("why", R, fy34, HALF, gridH, "Left: policy movement against final return on Spread. Right: final return with and without a KL limit");
cap("Figure 3.", "Movement: |mean probability ratio − 1| × 1000. Right: 3 seeds with ReLU networks (main sweep uses Tanh), so absolute returns differ from Fig. 2. Early stopping triggers after 5–7 updates on average.",
  R, fy34 + gridH + 0.16, HALF, 1.10);

// ── BenchMARL  |  Competitive Tag  |  Limits & Takeaways ──
y = 34.30;
const G3 = 0.85, W5 = 13.7, W6 = 8.45, W7 = W - W5 - W6 - 2 * G3;
const X6 = L + W5 + G3, X7 = X6 + W6 + G3;
vrule(L + W5 + G3 / 2, y + 0.15, 9.00);
vrule(X6 + W6 + G3 / 2, y + 0.15, 11.55);

H("Reproduction in BenchMARL", L, y, W5, 38);
T([
  p("We re-implemented MAPPO in BenchMARL [4]. On Comm, it finishes ~1–2 return below the authors’ code across settings (with or without normalization), yet still outperforms QMIX and MADDPG.")
], { x: L, y: y + 0.92, w: W5, h: 1.70, fontSize: 30 });
const fy5 = y + 2.75, fh5 = 4.95, bw5 = fh5 * 1160 / 960, aw5 = fh5 * 1500 / 960;
const scale5 = Math.min(1, (W5 - 0.3) / (bw5 + aw5));
const bw = bw5 * scale5, aw = aw5 * scale5, fh = fh5 * scale5;
pic("bench", L, fy5, bw, fh, "Final return on Comm of MAPPO, QMIX and MADDPG in BenchMARL and in the paper");
pic("ablation", L + W5 - aw, fy5, aw, fh, "Final return on Comm for seven settings: the paper, our runs of the authors' code, and BenchMARL MAPPO with and without normalization");
cap("Figure 4.", "3 seeds, error bars: SD. Left: MAPPO 15×1; QMIX and MADDPG use authors’ settings. Right: all Tanh; authors’ code shows our runs (seeds 1–3); “no norm.” disables value and advantage normalization.",
  L, fy5 + fh + 0.18, W5, 1.45);

H("Competitive Task (Tag)", X6, y, W6, 38);
T([
  p("Predators trained with independent PPO against a fixed prey rank the five reuse settings "),
  b("exactly as Spread does"),
  p(", confirming the effect in competitive games.")
], { x: X6, y: y + 0.92, w: W6, h: 2.45, fontSize: 30 });
const tagH = W6 * 780 / 1920, fy6 = y + 3.65;
pic("tag", X6, fy6, W6, tagH, "Predator touches per episode for five settings on Tag");
cap("Figure 5.", "Mean touches per episode over 10M training steps (dots: individual seeds). We first fixed a bug in the authors’ Tag physics that applied acceleration twice.",
  X6, fy6 + tagH + 0.20, W6, 1.75);

// ── References (only works cited in-text, spanning beneath BenchMARL and Competitive Task) ──
const refY = 43.60, Wref = W5 + G3 + W6, refColW = (Wref - 0.65) / 2;
T("References", { x: L, y: refY, w: Wref, h: 0.45, fontSize: 28, bold: true, color: ACCENT, valign: "bottom", objectName: "References" });
const makeRefs = (items) => {
  const runs = [];
  items.forEach(([num, authors, title, venue], i) => {
    runs.push({ text: `[${num}] `, options: { bold: true, color: ACCENT } });
    runs.push({ text: authors + " " });
    runs.push({ text: title + " ", options: { italic: true } });
    runs.push({ text: venue, options: i < items.length - 1 ? { paraSpaceAfter: 7, breakLine: true } : {} });
  });
  return runs;
};
const refsL = [
  ["1", "C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu.", "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.", "NeurIPS Datasets & Benchmarks, 2022."],
  ["2", "J. G. Kuba, R. Chen, M. Wen, Y. Wen, F. Sun, J. Wang, Y. Yang.", "Trust Region Policy Optimisation in Multi-Agent Reinforcement Learning.", "ICLR, 2022."]
];
const refsR = [
  ["3", "R. F. J. Dossa, S. Huang, S. Ontañón, T. Matsubara.", "An Empirical Investigation of Early Stopping Optimizations in Proximal Policy Optimization.", "IEEE Access, 9:117981–117992, 2021."],
  ["4", "M. Bettini, A. Prorok, V. Moens.", "BenchMARL: Benchmarking Multi-Agent Reinforcement Learning.", "JMLR, 25(217):1–10, 2024."]
];
T(makeRefs(refsL), { x: L, y: refY + 0.54, w: refColW, h: 1.9, fontSize: 19.5, color: MUTED, lineSpacingMultiple: 1.13 });
T(makeRefs(refsR), { x: L + refColW + 0.65, y: refY + 0.54, w: refColW, h: 1.9, fontSize: 19.5, color: MUTED, lineSpacingMultiple: 1.13 });

H("Limits & Takeaways", X7, y, W7, 38);
const bullets = [
  [b("Code–paper mismatch: "), p("on Comm, the paper specifies Tanh while the authors’ script runs ReLU. Final returns match, though ReLU learns faster.")],
  [b("BenchMARL on Spread: "), p("BenchMARL crashed on Spread, restricting cross-framework comparison to Comm.")],
  [b("High-reuse instability: "), p("in BenchMARL at 15×4, 1 of 3 seeds collapsed to −24 instead of −14.")],
  [b("KL-test scope: "), p("evaluated on one task (Spread), one threshold (0.0078), and 3 seeds.")],
  [b("Practical rule: "), p("on hard tasks, use 5–10 epochs with 1 mini-batch, or cap per-batch KL divergence.")]
];
const bulletRuns = [];
bullets.forEach((parts, i) => {
  bulletRuns.push({ text: "•  ", options: { bold: true, color: ACCENT } });
  parts.forEach((part, j) => {
    const opts = { ...(part.options || {}) };
    if (j === parts.length - 1 && i < bullets.length - 1) {
      opts.paraSpaceAfter = 13;
      opts.breakLine = true;
    }
    bulletRuns.push({ text: part.text, options: opts });
  });
});
T(bulletRuns, { x: X7, y: y + 0.92, w: W7, h: 10.6, fontSize: 28, lineSpacingMultiple: 1.14 });

s.addNotes("Pitch, 3 to 5 minutes: 1) Question: how often should MAPPO reuse each batch? 2) We reproduce the paper: 14 of 15 results within 0.5. 3) All nine settings: only Spread is sensitive. 4) Why: policy movement, tested with a KL limit. 5) Reproduction in BenchMARL: on Comm MAPPO ends about 1 to 2 below our runs of the authors' code at every setting, with or without normalization, and still beats QMIX and MADDPG, and Tag ranks the settings like Spread. 6) Limitations & practical takeaway.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
