// Builds ../P59_poster_A0.pptx (A0 portrait). Text stays editable; figures come from figures.py.
const fs = require("fs"), path = require("path"), pptxgen = require("pptxgenjs"), JSZip = require("jszip");
const OUT = path.join(__dirname, "..", "P59_poster_A0.pptx"), FIG = path.join(__dirname, "..", "figures");
const THEME = { name: "P59 poster", headFontFace: "Arial", bodyFontFace: "Arial", colors: {
  dk1: "1A1C22", lt1: "FFFFFF", dk2: "555A66", lt2: "F0F3FB", accent1: "0028A5", accent2: "2A78D6", accent3: "1BAF7A",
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
const pres = new pptxgen(); pres.defineLayout({ name: "A0", width: 33.11, height: 46.81 }); pres.layout = "A0";
pres.title = "Reusing data too often hurts MAPPO on hard tasks"; pres.author = "Group P59";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
const C = pres.SchemeColor, L = 1.25, W = 30.61, GAP = 0.8, HALF = (W - GAP) / 2, R = L + HALF + GAP;
pres.defineSlideMaster({ title: "POSTER", background: { color: C.background1 }, objects: [
  { rect: { x: 0, y: 0, w: 33.11, h: 5.75, fill: { color: C.accent1 } } },
  { placeholder: { options: { name: "title", type: "title", x: L, y: 0.6, w: W, h: 1.75, fontSize: 84, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } }] });
const s = pres.addSlide({ masterName: "POSTER" });
s.addText(pres.title, { placeholder: "title" });
let n = 0;
const T = (runs, o) => s.addText(runs, { isTextBox: true, margin: 0, fontSize: 32, color: C.text1, valign: "top", align: "left", objectName: `Text ${++n}`, ...o });
const H = (t, x, y, w, fontSize = 48) => T(t, { x, y, w, h: 0.85, fontSize, bold: true, color: C.accent1, valign: "middle", objectName: t });
const cap = (t, x, y, w, h = 0.9) => T(t, { x, y, w, h, fontSize: 24, color: C.text2 });
const pic = (f, x, y, w, h, altText) => s.addImage({ path: path.join(FIG, f + ".png"), x, y, w, h, altText, objectName: "Figure " + f });
const b = (t) => ({ text: t, options: { bold: true } }), p = (t) => ({ text: t });

T("[Re] The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (Yu et al., NeurIPS 2022)", { x: L, y: 2.5, w: W, h: 0.85, fontSize: 43, color: C.background1, valign: "middle" });
T("Matthias Berchtold,  Lukas Hasler,  Xingrun Quan,  Bilal Waraich", { x: L, y: 3.6, w: W, h: 0.75, fontSize: 40, bold: true, color: C.background1, valign: "middle" });
T("Group P59  ·  Reinforcement Learning, autumn 2026  ·  University of Zurich  ·  Supervisor: Till Freihaut", { x: L, y: 4.4, w: W, h: 0.7, fontSize: 34, color: C.background1, valign: "middle" });

// Key results
const kw = (W - 2 * 0.6) / 3;
[["14 of 15", "paper results reproduced to within 0.5 of the paper’s return"],
 ["−112 → −128", "return on the hard task when updates per batch go from 5 to 60"],
 ["−131 → −113", "return at 15 epochs, 2 mini-batches once we limit how far the policy moves"]].forEach(([big, small], i) => {
  const x = L + i * (kw + 0.6);
  s.addShape(pres.ShapeType.roundRect, { x, y: 6.6, w: kw, h: 3.05, rectRadius: 0.2, fill: { color: C.background2 }, objectName: "Key result card " + (i + 1) });
  T(big, { x: x + 0.45, y: 6.8, w: kw - 0.9, h: 1.25, fontSize: 76, bold: true, color: C.accent1, valign: "middle" });
  T(small, { x: x + 0.45, y: 8.15, w: kw - 0.9, h: 1.2, fontSize: 32 });
});

// 1 question + tasks
let y = 10.3;
H("1  What we tested", L, y, HALF);
T([{ text: "MAPPO is PPO for teams: each agent acts on its own view, and a critic that sees everything guides training. PPO trains on every batch of experience several times:", options: { breakLine: true } }], { x: L, y: y + 1.0, w: HALF, h: 1.65 });
s.addShape(pres.ShapeType.roundRect, { x: L, y: y + 2.85, w: HALF, h: 1.1, rectRadius: 0.15, fill: { color: C.background2 }, objectName: "Formula background" });
T([b("epochs × mini-batches = updates per batch")], { x: L, y: y + 2.85, w: HALF, h: 1.1, fontSize: 38, align: "center", valign: "middle", color: C.accent1 });
T([b("The paper’s advice: "), p("at most 10 epochs on hard tasks, 15 on easy ones, and no mini-batches. We tested it with the authors’ code: 9 settings, 3 cooperative tasks, 10 seeds each.")], { x: L, y: y + 4.25, w: HALF, h: 1.65 });
pic("envs", R, y + 0.05, HALF, HALF * 4.15 / 15.2, "Sketches of the four tasks: Spread, Reference, Comm and Tag");
const ew = HALF / 4, ey = y + 0.05 + HALF * 4.15 / 15.2 + 0.2;
[["Hard. ", "3 agents cover 3 landmarks without colliding."], ["Easy. ", "Each agent knows only the other’s goal."], ["Easy. ", "The speaker sees the goal, the listener moves."], ["Competitive. ", "3 predators chase 1 faster prey."]]
  .forEach(([a, t], i) => T([b(a), p(t)], { x: R + i * ew + 0.06, y: ey, w: ew - 0.25, h: 1.8, fontSize: 27 }));

// 2 reproduction
y = 16.8;
H("2  The paper’s results hold", L, y, W);
T([p("On Spread, 5 and 10 epochs beat 15, and splitting into mini-batches lowers the return. "), b("5 epochs learns slowest but ends best"), p(": it passes 10 epochs only after about 15 million steps.")], { x: L, y: y + 1.0, w: W, h: 1.1 });
pic("repro", L, y + 2.1, W, W * 6.7 / 30.6, "Learning curves on Spread for ours and the paper, and the difference between our and the paper's final returns for all 15 settings");
cap("Curves: mean of 10 seeds, 5-point rolling average, 95% confidence band. Final return: mean of the last 10% of training. Paper values are read off its Figure 6. Labels: epochs × mini-batches.", L, y + 2.15 + W * 6.7 / 30.6, W, 0.5);

// 3 grid | 4 why
y = 26.6; const fy = y + 2.75;
H("3  Only the hard task is sensitive", L, y, HALF);
T([p("On Spread, epochs and mini-batches add up, and 15×4 collapses. "), b("Not in the paper: "), p("2 mini-batches do no harm at 5 epochs, but 4 do (p < 0.001).")], { x: L, y: y + 1.0, w: HALF, h: 1.65 });
pic("grid", L, fy, HALF, HALF * 5.5 / 14.9, "Final return for all nine combinations of epochs and mini-batches on Spread, Reference and Comm");
cap("Final return, mean ± SD of 10 seeds. Darker: further below the best setting of that task. Comm with ReLU, as in the authors’ script.", L, fy + HALF * 5.5 / 14.9 + 0.1, HALF);
H("4  Why: the policy moves too far", R, y, HALF);
T([p("More movement per batch goes with lower return (ρ = −0.96). "), b("Our test: "), p("stop training on a batch once the KL divergence from the old policy passes a limit. 15×2 recovers, and 5×1 barely changes.")], { x: R, y: y + 1.0, w: HALF, h: 1.65 });
pic("why", R, fy, HALF, HALF * 5.5 / 14.9, "Left: policy movement against final return on Spread. Right: final return with and without a KL limit");
cap("Movement: |mean probability ratio − 1| × 1000. Right: 3 seeds with ReLU networks (the main sweep uses Tanh), so values differ from panel 3. The limit stops after 5 to 7 updates on average.", R, fy + HALF * 5.5 / 14.9 + 0.1, HALF);

// 5 | 6 | 7 (5 is wider for its two figures)
y = 36.6; const G3 = 0.6, W5 = 13.6, W6 = 9.0, W7 = W - W5 - W6 - 2 * G3, x2 = L + W5 + G3, x3 = x2 + W6 + G3, cy = y + 2.85;
H("5  Reproduction through BenchMARL", L, y, W5, 44);
T([p("We rebuilt MAPPO in BenchMARL. On Comm it ends about 1 to 2 below the authors\u2019 code, but still beats QMIX and MADDPG.")], { x: L, y: y + 1.0, w: W5, h: 1.0 });
const fy5 = y + 2.15, fh = 4.8, bw = 5.8, aw = 7.5;
pic("bench", L, fy5, bw, fh, "Final return on Comm of MAPPO, QMIX and MADDPG in BenchMARL and in the paper");
pic("ablation", L + W5 - aw, fy5, aw, fh, "Final return on Comm for seven settings: the paper, our runs of the authors' code, and BenchMARL MAPPO with and without normalization");
cap("3 seeds (15\u00d74: 2), bars: SD. Left: MAPPO 15\u00d71; QMIX, MADDPG: authors\u2019 settings. Right: all Tanh; authors\u2019 code: our runs, 10 seeds (none at 15\u00d72, 15\u00d74); \u201cno norm.\u201d: no value or advantage normalization.", L, fy5 + fh + 0.1, W5, 0.75);
H("6  A competitive game agrees", x2, y, W6, 44);
T([p("Predators trained with independent PPO against a fixed prey rank the settings "), b("exactly as Spread does"), p(".")], { x: x2, y: y + 1.0, w: W6, h: 1.75 });
pic("tag", x2, cy, W6, W6 * 3.9 / 9.6, "Predator touches per episode for five settings on Tag");
cap("Average over 10M training steps; dots are seeds. We first fixed the authors\u2019 Tag physics, which applied acceleration twice.", x2, cy + W6 * 3.9 / 9.6 + 0.1, W6);
H("7  Limits and surprises", x3, y, W7, 44);
const li = ["Paper and code disagree: on Comm the paper says Tanh, the script runs ReLU. Final returns match, but ReLU learns faster.",
  "BenchMARL crashed on Spread, so its comparison misses the hard task.",
  "In BenchMARL, one of 3 seeds at 15\u00d74 ended near \u221224 instead of \u221214.",
  "The KL test covers one task, one limit and 3 seeds."];
T(li.map((t, i) => ({ text: t, options: { bullet: { indent: 26 }, paraSpaceAfter: 12, breakLine: i < li.length - 1 } })), { x: x3, y: y + 1.0, w: W7, h: 7.3, fontSize: 30 });
s.addShape(pres.ShapeType.roundRect, { x: L, y: 45.05, w: W, h: 1.2, rectRadius: 0.15, fill: { color: C.accent1 }, objectName: "Take-home background" });
T([b("Take home:  "), p("on hard tasks, use 5 to 10 epochs without mini-batches, or limit how far the policy moves per batch.")], { x: L + 0.45, y: 45.05, w: W - 0.9, h: 1.2, fontSize: 38, color: C.background1, valign: "middle" });

s.addNotes("Pitch, 3 to 5 minutes: 1) Question: how often should MAPPO reuse each batch? 2) We reproduce the paper: 14 of 15 results within 0.5. 3) All nine settings: only Spread is sensitive. 4) Why: policy movement, tested with a KL limit. 5) Reproduction in BenchMARL: on Comm MAPPO ends about 1 to 2 below our runs of the authors' code at every setting, with or without normalization, and still beats QMIX and MADDPG, and Tag ranks the settings like Spread. 6) Limits.");
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })();
