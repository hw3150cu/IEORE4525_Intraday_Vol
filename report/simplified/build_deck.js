// Build the simplified report as an editable PowerPoint deck (native tables and charts, theme, layouts, sections).
// Usage: node report/simplified/build_deck.js   (needs `npm install pptxgenjs`)
// Writes report/IEOR4525_Final_Report_Simplified.pptx. Every number comes from the simplified report
// (report/simplified/report_simplified.md); speaker notes name the source table.

const path = require("path");
const pptxgen = require("pptxgenjs");

const REPORT = path.resolve(__dirname, "..");
const FIG = (name) => path.join(REPORT, "figures", name + ".png");
const OUT = path.join(REPORT, "IEOR4525_Final_Report_Simplified.pptx");
const APPLY_THEME = process.env.PPTX_APPLY_THEME; // path to the pptx skill's apply_theme.js, optional

const THEME = {
  name: "Intraday Volatility",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EEF3F4",
    accent1: "0B3C49", accent2: "E07A1F", accent3: "4F8A8B", accent4: "9DB4C0", accent5: "C44536", accent6: "6B7B80",
    hlink: "0B6E99", folHlink: "5B4F8F",
  },
};
const HEX = THEME.colors;
const SERIES = [HEX.accent3, HEX.accent2, HEX.accent1, HEX.accent4, HEX.accent5, HEX.accent6];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33" x 7.5"
pres.title = "Forecasting Intraday Volatility: Simplified Report";
pres.author = 'Team "ML Research"';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
const FOOTER = { text: { text: "IEOR 4525 · Forecasting Intraday Volatility", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent6 } } };
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.accent1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 44, bold: true, color: C.background1, align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.8, y: 3.45, w: 11.7, h: 0.7, fontSize: 24, color: C.accent2, align: "left" }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: 0.8, y: 4.6, w: 11.7, h: 1.4, fontSize: 16, color: C.background1, align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
    FOOTER,
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6 },
});

// ---------- helpers ----------
let shapeNo = 0;
const name = (kind) => `${kind}-${++shapeNo}`;
const isNum = (v) => /^[−+\-]?[0-9.,]+%?$/.test(String(v).trim()) || String(v).trim() === "—";

function slideWith(title, section, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}

function table(slide, header, body, o) {
  const fs = o.fontSize || 12;
  const rows = [header.map((h, j) => ({
    text: h, options: { bold: true, color: C.background1, fill: { color: C.accent1 }, align: j === 0 ? "left" : "center", valign: "middle" },
  }))];
  body.forEach((r, i) => rows.push(r.map((cell, j) => ({
    text: String(cell),
    options: {
      bold: (o.boldRows || []).includes(i), color: C.text1, valign: "middle",
      fill: { color: i % 2 ? C.background2 : C.background1 },
      align: j > 0 && isNum(cell) ? "right" : "left",
    },
  }))));
  slide.addTable(rows, {
    x: o.x, y: o.y, w: o.w, colW: o.colW, fontSize: fs, margin: 3,
    border: { type: "solid", pt: 0.5, color: "C9D4D6" }, objectName: o.name || name("table"),
  });
}

function caption(slide, text, x, y, w, h = 0.5) {
  slide.addText(text, { x, y, w, h, fontSize: 11, italic: true, color: C.accent6, isTextBox: true, margin: 0, objectName: name("caption") });
}

function bullets(slide, items, x, y, w, h, fontSize = 15) {
  const runs = [];
  items.forEach((it, i) => {
    const [head, rest] = Array.isArray(it) ? it : [null, it];
    const last = i === items.length - 1;
    if (head) runs.push({ text: head + " ", options: { bold: true, color: C.text2, bullet: true } });
    runs.push({ text: rest, options: { color: C.text1, bullet: head ? false : true, breakLine: !last } });
  });
  slide.addText(runs, { x, y, w, h, fontSize, valign: "top", paraSpaceAfter: 6, isTextBox: true, objectName: name("bullets") });
}

function card(slide, x, y, w, h, head, body, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || C.background2 }, line: { color: opts.fill || C.background2 },
    objectName: name("card"),
  });
  const runs = [{ text: head, options: { bold: true, fontSize: opts.headSize || 16, color: opts.headColor || C.accent1, breakLine: true } }];
  runs.push({ text: body, options: { fontSize: opts.bodySize || 14, color: opts.bodyColor || C.text1 } });
  slide.addText(runs, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: h - 0.2, valign: "top", paraSpaceAfter: 4, isTextBox: true, objectName: name("card-text") });
}

function stat(slide, x, y, w, value, label, size = 40) {
  slide.addText([
    { text: value, options: { fontSize: size, bold: true, color: C.accent2, breakLine: true } },
    { text: label, options: { fontSize: 13, color: C.text1 } },
  ], { x, y, w, h: 1.25, align: "left", valign: "top", isTextBox: true, margin: 0, objectName: name("stat") });
}

function figure(slide, file, x, y, w, ratio, alt) {
  slide.addImage({ path: FIG(file), x, y, w, h: w / ratio, altText: alt, objectName: name("figure") });
}

const chartText = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent6, catAxisLabelFontSize: 12,
  valAxisLabelFontSize: 11, dataLabelFontSize: 10, legendFontSize: 12, titleFontSize: 14, titleColor: HEX.dk2,
  valGridLine: { color: "DDE5E7", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b",
};

// ================= 1. Introduction =================
pres.addSection({ title: "1. Introduction" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "1. Introduction" });
  s.addText("Forecasting Intraday Volatility", { placeholder: "title" });
  s.addText("Result report: simplified version", { placeholder: "subtitle" });
  s.addText([
    { text: 'Team "ML Research": Matthew, Hao, Cheryl, Myron, Adam', options: { breakLine: true } },
    { text: "Professor Daniel Bienstock · IEOR 4525 · Fall 2026" },
  ], { placeholder: "meta" });
  s.addNotes("Companion to report/IEOR4525_Final_Report_Simplified.pdf. Every number comes from the full report or committed result files.");
}
{
  const s = slideWith("July 2021: Blend-3 is best at every horizon", "1. Introduction",
    "Table 1.1 of the simplified report (official single July pass, equal-weight R² against the historical-volatility benchmark).");
  table(s, ["Model", "H = 5", "H = 15", "H = 30"], [
    ["Historical-volatility benchmark", "0.000", "0.000", "0.000"],
    ["Lasso (linear)", "0.420", "0.400", "0.400"],
    ["Tuned XGBoost, Wave 3", "0.423", "0.411", "0.417"],
    ["Tuned XGBoost, Wave 4", "0.425", "0.410", "0.417"],
    ["Blend-3 (Lasso + Wave 3 + Wave 4)", "0.426", "0.413", "0.420"],
  ], { x: 0.6, y: 1.5, w: 7.4, colW: [4.1, 1.1, 1.1, 1.1], fontSize: 14, boldRows: [4], name: "table-1-1" });
  caption(s, "Table 1.1. Official single July pass. Out-of-sample R² against the benchmark (past realized volatility), each of the 17 stocks weighted equally.", 0.6, 4.15, 7.4, 0.6);
  stat(s, 8.7, 1.5, 4.0, "0.42–0.43", "Blend-3 R² in July: about 42% of the benchmark's squared error removed");
  stat(s, 8.7, 3.0, 4.0, "17 / 17", "stocks where every learned model beats the benchmark in July");
  stat(s, 8.7, 4.5, 4.0, "1 pass", "July was scored once, after every choice was frozen");
}
{
  const s = slideWith("Final model Blend-4: best on comparable rows", "1. Introduction",
    "Table 1.2 and Table 8.8 of the simplified report. Chronos-3 forecasts once every H minutes, so all models are re-scored on exactly those rows. Source: experiments/chronos/results/grid_all_models.csv. July numbers were computed after the official pass.");
  table(s, ["Model", "Mar–Jun H=5", "H=15", "H=30", "July H=5", "H=15", "H=30"], [
    ["Benchmark", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000"],
    ["Lasso", "0.439", "0.399", "0.457", "0.412", "0.403", "0.464"],
    ["Wave 3", "0.448", "0.411", "0.464", "0.413", "0.419", "0.490"],
    ["Wave 4", "0.450", "0.413", "0.465", "0.416", "0.417", "0.491"],
    ["Chronos-3 alone", "0.428", "0.399", "0.450", "0.412", "0.383", "0.456"],
    ["Blend-3", "0.451", "0.417", "0.473", "0.417", "0.419", "0.490"],
    ["Blend-4 (final)", "0.451", "0.420", "0.476", "0.419", "0.420", "0.492"],
  ], { x: 0.6, y: 1.45, w: 7.6, colW: [1.9, 1.0, 0.9, 0.9, 1.0, 0.95, 0.95], fontSize: 13, boldRows: [6], name: "table-1-2" });
  caption(s, "Table 1.2. Equal-weight R² on the rows Chronos-3 forecasts (one every H minutes per stock); the same rows for every model.", 0.6, 4.75, 7.6, 0.5);
  s.addChart(pres.charts.BAR, [
    { name: "March–June", labels: ["H = 5", "H = 15", "H = 30"], values: [0.0006, 0.0023, 0.0029] },
    { name: "July (after the official pass)", labels: ["H = 5", "H = 15", "H = 30"], values: [0.0022, 0.0012, 0.0019] },
  ], {
    x: 8.5, y: 1.4, w: 4.3, h: 4.0, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0000", valAxisLabelFormatCode: "0.000",
    showTitle: true, title: "Gain of Blend-4 over Blend-3 (R²)", ...chartText, objectName: "chart-blend4-gain",
  });
  bullets(s, [["Blend-4 =", "0.95 × Blend-3 + 0.05 × Chronos-3 (31.67% each to Lasso, Wave 3, Wave 4; 5% to Chronos-3)."],
    ["Every 95% interval of the gain is above zero.", "Official July result stays Blend-3."]], 0.6, 5.3, 12.1, 1.4, 14);
}
{
  const s = slideWith("Six project questions, six answers", "1. Introduction", "Section 1.2 and Section 8.3 of the simplified report.");
  const qa = [
    ["1 · Horizon", "Longer horizons are easier in absolute terms; our gain over the benchmark is about the same at every horizon (R² ≈ 0.41–0.43 in July)."],
    ["2 · Quote data", "Spreads and quote-midpoint volatility help, modestly; order-flow imbalance adds nothing."],
    ["3 · Pooling", "One model on all 17 stocks with stock effects beats one model per stock; the gap grows with the horizon."],
    ["4 · Linear vs trees", "Trees win at short horizons and at the open and close; they tie at 30 minutes. Averaging both is best."],
    ["5 · New stocks", "A pooled model forecasts an unseen stock at a cost of only about 0.01 in R²."],
    ["6 · Practice", "Useful if features are refreshed every few minutes; the models under-react to turbulent days; illiquid stocks need their own treatment."],
  ];
  qa.forEach(([h, b], i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.65, 3.9, 2.45, h, b));
}

// ================= 2. Data cleaning =================
pres.addSection({ title: "2. Data Cleaning" });
{
  const s = slideWith("Data cleaning in seven steps", "2. Data Cleaning", "Section 2 and Table 2.1 of the simplified report.");
  const steps = [
    ["Parse", "Read trade, bid and ask blocks separately"],
    ["Clock", "New York time; complete one-minute grid per day"],
    ["Merge", "Join on timestamp, never row position; 09:30–16:00 ET"],
    ["Fill", "Carry prices forward; activity = 0; staleness flags"],
    ["Check", "Bid ≤ ask: rare, non-systematic violations kept"],
    ["Returns", "Log returns within a session only"],
    ["Targets", "Invalid if the window crosses the close or a gap"],
  ];
  steps.forEach(([h, b], i) => {
    const x = 0.6 + (i % 4) * 3.05, y = 1.5 + Math.floor(i / 4) * 2.0;
    s.addShape(pres.shapes.OVAL, { x, y: y + 0.05, w: 0.55, h: 0.55, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: name("step-dot") });
    s.addText(String(i + 1), { x, y: y + 0.05, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, isTextBox: true, margin: 0, objectName: name("step-no") });
    s.addText([{ text: h, options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } }, { text: b, options: { fontSize: 14, color: C.text1 } }],
      { x: x + 0.7, y, w: 2.2, h: 1.6, valign: "top", isTextBox: true, margin: 0, objectName: name("step-text") });
  });
  card(s, 9.75, 3.5, 3.0, 2.9, "The cleaned panel",
    "17 stocks, January–July 2021, regular hours. COIN starts on 14 April 2021. TGP and USX are illiquid. Final panel: 873,103 stock-minutes × 184 columns.", { bodySize: 13 });
}

// ================= 3. Features =================
pres.addSection({ title: "3. Feature Engineering" });
{
  const s = slideWith("Twelve feature groups, and why each should help", "3. Feature Engineering", "Table 3.1 of the simplified report.");
  table(s, ["Group", "What it measures", "Literature"], [
    ["Recent volatility", "Log realized volatility over the last 5–60 minutes", "Andersen et al. (2003)"],
    ["Session-to-date volatility", "Volatility since the open, adjusted for time elapsed", "Andersen & Bollerslev (1997)"],
    ["Multi-day memory", "Previous day's and 5- and 20-day average volatility", "Corsi (2009)"],
    ["Market factor", "Average volatility of the other 16 stocks", "Zhang et al. (2024)"],
    ["Quote-midpoint volatility", "Volatility of the bid–ask midpoint", "Zhang, Mykland & Aït-Sahalia (2005)"],
    ["Jumps, up/down variance", "Smooth vs jump parts; up vs down moves", "Barndorff-Nielsen & Shephard (2004)"],
    ["Price range", "High–low range; position in the recent range", "Alizadeh, Brandt & Diebold (2002)"],
    ["Trading activity", "Trades, volume, dollar volume, trade size", "Jones, Kaul & Lipson (1994)"],
    ["Spreads and liquidity", "Spread level and variability; price impact per dollar", "Amihud (2002)"],
    ["Returns and shape", "Signed and absolute returns, skewness, kurtosis, gap", "Bollerslev et al. (2018)"],
    ["Calendar", "Minutes since open, time-of-day waves, weekday", "Andersen & Bollerslev (1998a)"],
    ["Imbalance and staleness", "Bid vs ask activity; stale-quote flags", "—"],
  ], { x: 0.6, y: 1.4, w: 12.1, colW: [3.0, 5.6, 3.5], fontSize: 12, name: "table-3-1" });
}
{
  const s = slideWith("Feature views and January–February screening", "3. Feature Engineering", "Tables 3.2 and 3.3 of the simplified report.");
  table(s, ["View", "Columns", "Used by"], [
    ["Linear basis", "109", "OLS, Ridge, Lasso"],
    ["Candidate pool", "123", "Untuned XGBoost, Waves 1–2"],
    ["Full tree pool", "173", "Tuned XGBoost, Waves 3–4"],
  ], { x: 0.6, y: 1.5, w: 5.7, colW: [1.9, 1.1, 2.7], fontSize: 14, name: "table-3-2" });
  caption(s, "Table 3.2. Feature views of the frozen dataset (dataset-v4).", 0.6, 3.15, 5.7);
  table(s, ["H", "Raw", "+ logs", "+ decomposition", "Gain at open"], [
    ["5", "0.431", "0.449", "0.453", "+0.005"],
    ["15", "0.279", "0.382", "0.382", "+0.021"],
    ["30", "0.170", "0.377", "0.380", "+0.020"],
  ], { x: 6.9, y: 1.5, w: 5.8, colW: [0.6, 1.0, 1.1, 1.7, 1.4], fontSize: 14, name: "table-3-3" });
  caption(s, "Table 3.3. January → February screening with a simple Ridge model (R² against the benchmark).", 6.9, 3.15, 5.8);
  bullets(s, [["No future data:", "rolling windows never bridge gaps; daily features use completed sessions; preprocessing fitted on training rows only."],
    ["Log scale matters most;", "the decomposition features help most at the open."],
    ["Diminishing returns:", "173 features span only about 31–36 effective dimensions."]], 0.6, 4.0, 12.1, 2.6, 15);
}
{
  const s = slideWith("Feature map: volatility signals are strongest", "3. Feature Engineering", "Figure 3.1 of the simplified report.");
  figure(s, "feat_appendix_architecture_map", 0.9, 1.35, 11.5, 2.467, "Feature groups and their January–February signal strength");
  caption(s, "Figure 3.1. The 123 core features by group (left) and each group's strongest link to the 15-minute target on January–February data (right).", 0.9, 6.15, 11.5);
}

// ================= 4. Validation =================
pres.addSection({ title: "4. Validation & Baseline" });
{
  const s = slideWith("Walk-forward validation and a single July pass", "4. Validation & Baseline", "Table 4.1 and Section 4.1 of the simplified report.");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul"];
  const x0 = 2.3, cw = 1.25;
  months.forEach((m, j) => s.addText(m, { x: x0 + j * cw, y: 1.4, w: cw, h: 0.4, align: "center", fontSize: 14, bold: true, color: C.text2, isTextBox: true, margin: 0, objectName: name("month") }));
  const folds = [["Fold 1", 2, 2], ["Fold 2", 3, 3], ["Fold 3", 4, 4], ["Fold 4", 5, 5], ["Final", 6, 6]];
  folds.forEach(([label, train, score], i) => {
    const y = 1.95 + i * 0.62;
    s.addText(label, { x: 0.6, y, w: 1.6, h: 0.45, fontSize: 14, bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0, objectName: name("fold") });
    s.addShape(pres.shapes.RECTANGLE, { x: x0, y, w: train * cw - 0.05, h: 0.45, fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: name("train") });
    s.addShape(pres.shapes.RECTANGLE, { x: x0 + train * cw, y, w: cw - 0.05, h: 0.45, fill: { color: label === "Final" ? C.accent2 : C.accent3 }, line: { color: label === "Final" ? C.accent2 : C.accent3 }, objectName: name("score") });
  });
  s.addText([{ text: "■ ", options: { color: C.accent4 } }, { text: "train   ", options: { color: C.text1 } }, { text: "■ ", options: { color: C.accent3 } },
    { text: "validate (choose models)   ", options: { color: C.text1 } }, { text: "■ ", options: { color: C.accent2 } }, { text: "July lockbox, scored once", options: { color: C.text1 } }],
    { x: 2.3, y: 5.1, w: 8.8, h: 0.4, fontSize: 13, isTextBox: true, margin: 0, objectName: "legend-folds" });
  bullets(s, [["Gap of at least H minutes", "between training and scoring; no random splits."],
    ["July lockbox:", "five frozen models and the blend rule fixed in writing, scored once on 8 December 2026."]], 0.6, 5.6, 12.1, 1.2, 14);
}
{
  const s = slideWith("The benchmark, and what it gets wrong", "4. Validation & Baseline", "Table 4.2 and Section 4.2 of the simplified report.");
  table(s, ["H", "Stocks", "RMSE", "QLIKE", "Rank corr.", "MZ slope"], [
    ["5", "All 17", "1.128", "0.286", "0.600", "0.40"], ["5", "Liquid 15", "0.618", "0.251", "0.666", "0.63"],
    ["15", "All 17", "0.509", "0.108", "0.793", "0.69"], ["15", "Liquid 15", "0.345", "0.095", "0.827", "0.81"],
    ["30", "All 17", "0.340", "0.075", "0.846", "0.79"], ["30", "Liquid 15", "0.290", "0.067", "0.868", "0.83"],
  ], { x: 0.6, y: 1.5, w: 6.4, colW: [0.6, 1.3, 1.1, 1.1, 1.2, 1.1], fontSize: 14, name: "table-4-2" });
  caption(s, "Table 4.2. Benchmark (past H-minute realized volatility), March–June, log scale. R² of every model is measured against it on the same rows; the headline averages R² over the 17 stocks with equal weight.", 0.6, 4.35, 6.4, 0.8);
  card(s, 7.4, 1.5, 5.3, 1.1, "Over-reacts", "MZ slope below 1: volatility mean-reverts.");
  card(s, 7.4, 2.75, 5.3, 1.1, "Window too short", "A 30-minute window rescaled to 5 minutes cuts RMSE by 19%.");
  card(s, 7.4, 4.0, 5.3, 1.1, "Ignores time of day and regime", "Over-predicts after the open, under-predicts into the close.");
  card(s, 7.4, 5.25, 5.3, 1.1, "Five minutes is mostly noise", "Sampling error ≈ 0.35 (log scale) sets an error floor.");
}

// ================= 5. Linear models =================
pres.addSection({ title: "5. Linear Models" });
{
  const s = slideWith("Linear models: Lasso chosen, estimators close", "5. Linear Models", "Table 5.1 of the simplified report (pooled with stock effects, liquid 15, nested forecasts).");
  table(s, ["H", "Model", "RMSE", "R²", "QLIKE", "MZ slope"], [
    ["5", "Benchmark", "0.618", "0", "0.251", "0.63"], ["5", "OLS", "0.462", "0.441", "0.152", "0.99"], ["5", "Lasso", "0.462", "0.442", "0.150", "1.03"], ["5", "Ridge", "0.465", "0.433", "0.151", "1.06"],
    ["15", "Benchmark", "0.345", "0", "0.095", "0.81"], ["15", "OLS", "0.270", "0.384", "0.058", "1.01"], ["15", "Lasso", "0.271", "0.383", "0.058", "1.03"], ["15", "Ridge", "0.270", "0.385", "0.058", "1.02"],
    ["30", "Benchmark", "0.290", "0", "0.067", "0.83"], ["30", "OLS", "0.227", "0.391", "0.039", "1.02"], ["30", "Lasso", "0.225", "0.399", "0.038", "1.02"], ["30", "Ridge", "0.227", "0.387", "0.039", "1.04"],
  ], { x: 0.6, y: 1.4, w: 6.4, colW: [0.6, 1.6, 1.0, 1.0, 1.1, 1.1], fontSize: 12, boldRows: [2, 6, 10], name: "table-5-1" });
  bullets(s, [["Squared error falls 38–44%", "against the benchmark; the MZ slope moves to about 1."],
    ["Features matter more than the estimator:", "re-scaled benchmark R² ≈ 0.18, + volatility memory 0.34, estimator choice ≈ 0.01."],
    ["Protocol fixed in advance;", "a more complex model must score 0.002 higher and win 3 of 4 months."],
    ["Reliable forecaster, unreliable selector:", "bootstrap forecasts correlate ≥ 0.998, but correlated features swap."]], 7.4, 1.4, 5.3, 5.2, 15);
}
{
  const s = slideWith("Pooling wins, and models transfer to new stocks", "5. Linear Models", "Tables 5.2 and 5.3 of the simplified report.");
  table(s, ["Pipeline", "Model", "H=5", "H=15", "H=30"], [
    ["Pooled + stock effects", "Lasso", "0.439", "0.388", "0.401"], ["Pooled + stock effects", "OLS", "0.438", "0.390", "0.394"],
    ["Pooled", "OLS", "0.435", "0.390", "0.400"], ["Pooled", "Lasso", "0.433", "0.387", "0.395"],
    ["Per stock", "Lasso", "0.438", "0.376", "0.370"], ["Per stock", "OLS", "0.316", "0.146", "0.027"],
  ], { x: 0.6, y: 1.5, w: 6.3, colW: [2.3, 1.0, 1.0, 1.0, 1.0], fontSize: 13, boldRows: [0], name: "table-5-2" });
  caption(s, "Table 5.2. Equal-weight R² by training pipeline, March–June, all 17 stocks.", 0.6, 4.25, 6.3);
  table(s, ["Held-out stock gets", "H=5", "H=15", "H=30"], [
    ["No information", "0.427 (0.434)", "0.370 (0.380)", "0.379 (0.392)"],
    ["Its past averages", "0.441 (0.442)", "0.379 (0.383)", "0.394 (0.399)"],
  ], { x: 7.2, y: 1.5, w: 5.5, colW: [1.6, 1.3, 1.3, 1.3], fontSize: 12, name: "table-5-3" });
  caption(s, "Table 5.3. Leave-one-stock-out R², chosen Lasso, liquid 15 (in brackets: trained with the stock).", 7.2, 3.0, 5.5);
  bullets(s, [["All 17 held-out stocks", "beat the benchmark."], ["Transfer cost:", "0.007–0.013 without information, 0.002–0.005 with past averages."],
    ["Per-stock OLS overfits", "(120–145 columns on one stock's history)."]], 7.2, 3.75, 5.5, 2.8, 15);
}
{
  const s = slideWith("Which feature groups carry the forecast", "5. Linear Models", "Table 5.5 and Figure 5.1 of the simplified report (drop-and-refit, Lasso, March–June).");
  const groups = ["Session-to-date vol", "Recent volatility", "Market factor", "Spreads & liquidity", "Trading activity", "Multi-day memory", "Returns & range position"];
  s.addChart(pres.charts.BAR, [
    { name: "H = 5", labels: groups, values: [0.68, 0.65, 0.50, 0.48, 0.42, 0.27, 0.14] },
    { name: "H = 15", labels: groups, values: [1.85, 1.74, 1.62, 1.46, 1.29, 0.74, 0.57] },
    { name: "H = 30", labels: groups, values: [3.46, 2.80, 2.35, 1.73, 1.51, 1.28, 0.54] },
  ], {
    x: 0.6, y: 1.35, w: 8.0, h: 5.4, barDir: "bar", barGrouping: "clustered", chartColors: SERIES.slice(0, 3), catAxisOrientation: "maxMin",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Increase in error (%) when the group is removed and the Lasso refitted", ...chartText, objectName: "chart-family-importance",
  });
  bullets(s, [["Seven groups carry the whole model;", "each one's value grows with the horizon."],
    ["Five groups add nothing (≤ 0.07%):", "up/down variance, higher moments, jumps, overnight gap, order-flow imbalance."],
    ["Read by group, not coefficient:", "features are highly correlated."]], 8.9, 1.5, 3.9, 5.0, 15);
}
{
  const s = slideWith("The model's edge decays within 15–30 minutes", "5. Linear Models", "Table 5.6 of the simplified report (rows after 10:30, liquid 15).");
  const ks = ["0", "1", "5", "15", "30", "60"];
  s.addChart(pres.charts.LINE, [
    { name: "H = 5", labels: ks, values: [0.445, 0.442, 0.432, 0.412, 0.380, 0.278] },
    { name: "H = 15", labels: ks, values: [0.373, 0.367, 0.345, 0.294, 0.206, -0.063] },
    { name: "H = 30", labels: ks, values: [0.353, 0.346, 0.320, 0.253, 0.127, -0.201] },
  ], {
    x: 0.6, y: 1.35, w: 8.0, h: 5.4, chartColors: SERIES.slice(0, 3), lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisMinVal: -0.25, valAxisMaxVal: 0.5, valAxisLabelFormatCode: "0.00", showCatAxisTitle: true, catAxisTitle: "Age of every feature (minutes)",
    catAxisTitleFontFace: "+mn-lt", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.accent6,
    showTitle: true, title: "R² against the fresh benchmark when features are k minutes old", ...chartText, objectName: "chart-signal-decay",
  });
  bullets(s, [["At 15 minutes,", "the model keeps 93% of its R² with 5-minute-old data, 79% at 15 and 55% at 30."],
    ["After an hour", "it is worse than the benchmark at 15 and 30 minutes."], ["Practical rule:", "refresh features every few minutes."]], 8.9, 1.5, 3.9, 5.0, 15);
}

// ================= 6. XGBoost =================
pres.addSection({ title: "6. XGBoost" });
{
  const s = slideWith("Untuned XGBoost: four controlled tests", "6. XGBoost", "Tables 6.1 and 6.2 of the simplified report (earlier feature version, 18 configurations per horizon).");
  table(s, ["Assumption", "H=5", "H=15", "H=30", "Conclusion"], [
    ["Quote features help", "9 of 9", "6 of 9", "9 of 9", "Yes"],
    ["Raw levels + per-stock z-scores", "5 of 6", "2 of 6", "3 of 6", "Best config used both"],
    ["Stock identity helps a pooled model", "6 of 6", "4 of 6", "3 of 6", "Mostly at 5 min"],
    ["Pooling across stocks helps", "10 of 12", "10 of 12", "10 of 12", "Yes"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [4.3, 1.4, 1.4, 1.4, 3.6], fontSize: 14, name: "table-6-1" });
  caption(s, "Table 6.1. Wins out of matched comparisons (a change wins when it lowers March–June RMSE). Settings: 250 trees, depth 3, learning rate 0.05.", 0.6, 3.6, 12.1);
  table(s, ["H", "Stock identity", "XGBoost RMSE", "Benchmark RMSE", "Reduction"], [
    ["5", "On", "0.828", "1.131", "26.8%"], ["15", "Off", "0.390", "0.509", "23.4%"], ["30", "Off", "0.266", "0.339", "21.5%"],
  ], { x: 0.6, y: 4.3, w: 7.5, colW: [0.7, 1.8, 1.7, 1.8, 1.5], fontSize: 14, name: "table-6-2" });
  caption(s, "Table 6.2. Winning untuned configurations (pooled, with quotes, raw levels + z-scores).", 0.6, 5.95, 7.5);
}
{
  const s = slideWith("Tuning in four waves", "6. XGBoost", "Tables 6.3 and 6.5 of the simplified report.");
  table(s, ["Round", "What changed", "H=5", "H=15", "H=30"], [
    ["Wave 1 (untuned)", "Predict log volatility directly; raw features; stock as a category", "0.443", "0.391", "0.389"],
    ["Wave 2", "First Optuna search, 50 trials, 123 features", "—", "0.392", "0.394"],
    ["Wave 3", "All 173 features; time-ordered inner split; learning-rate decay; 5 seeds", "0.448", "0.395", "0.402"],
    ["Wave 4", "Equal weight per stock in training; wider search; 5% stock dropout", "0.450", "0.399", "0.402"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [2.0, 6.7, 1.1, 1.1, 1.2], fontSize: 13, boldRows: [3], name: "table-6-3" });
  caption(s, "Table 6.3. March–June equal-weight R². Each round tuned inside earlier months only, then averaged five seeds.", 0.6, 3.85, 12.1);
  stat(s, 0.6, 4.5, 3.8, "+0.007–0.013", "R² gain of Wave 4 over untuned, significant in every month (t = 4.0–7.4)", 32);
  stat(s, 4.75, 4.5, 3.8, "+0.011", "Wave 4 over the Lasso at 5 and 15 minutes (t = 4.4, 2.7); a tie at 30", 32);
  stat(s, 8.9, 4.5, 3.8, "+0.011–0.015", "Blend-3 over the Lasso at every horizon (t = 3.8–6.7)", 32);
}
{
  const s = slideWith("All models on identical March–June rows", "6. XGBoost", "Table 6.4 of the simplified report (all 17 stocks).");
  table(s, ["Model", "Eq. R² H=5", "H=15", "H=30", "Pooled R² H=5", "H=15", "H=30"], [
    ["Benchmark", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000"],
    ["Lasso", "0.439", "0.388", "0.401", "0.461", "0.426", "0.412"],
    ["Per-stock tuned XGBoost", "0.425", "0.333", "0.305", "0.451", "0.389", "0.328"],
    ["Untuned XGBoost", "0.443", "0.391", "0.389", "0.452", "0.415", "0.398"],
    ["Wave 3", "0.448", "0.395", "0.402", "0.455", "0.421", "0.409"],
    ["Wave 4", "0.450", "0.399", "0.402", "0.464", "0.428", "0.411"],
    ["Blend-3", "0.450", "0.403", "0.413", "0.465", "0.432", "0.421"],
  ], { x: 0.6, y: 1.5, w: 9.0, colW: [2.6, 1.1, 1.0, 1.0, 1.3, 1.0, 1.0], fontSize: 14, boldRows: [6], name: "table-6-4" });
  caption(s, "Table 6.4. March–June out-of-sample R² on identical rows (full table with RMSE, QLIKE and MZ slope in the report).", 0.6, 4.9, 9.0);
  card(s, 9.9, 1.5, 2.8, 3.3, "Reading the table", "Tuning beats untuned; trees beat the Lasso at 5 and 15 minutes; per-stock trees are worst; the blend is best everywhere.", { bodySize: 14 });
}
{
  const s = slideWith("Trees win at the open and close; pooling helps COIN", "6. XGBoost", "Table 6.6 and Section 6.3 of the simplified report.");
  table(s, ["H", "Window", "Lasso", "Wave 4", "Wave 4 − Lasso"], [
    ["5", "Open (09:30–10:30)", "0.422", "0.453", "+0.030"], ["5", "Midday", "0.442", "0.448", "+0.007"], ["5", "Close (15:00–16:00)", "0.437", "0.453", "+0.016"],
    ["15", "Open", "0.451", "0.481", "+0.030"], ["15", "Midday", "0.379", "0.385", "+0.006"], ["15", "Close", "0.382", "0.408", "+0.026"],
    ["30", "Open", "0.657", "0.662", "+0.005"], ["30", "Midday", "0.357", "0.355", "−0.002"], ["30", "Close", "0.380", "0.400", "+0.020"],
  ], { x: 0.6, y: 1.4, w: 7.0, colW: [0.6, 2.4, 1.2, 1.2, 1.6], fontSize: 13, name: "table-6-6" });
  caption(s, "Table 6.6. March–June R² by time of day.", 0.6, 5.55, 7.0);
  card(s, 8.0, 1.4, 4.7, 2.1, "Pooling", "Per-stock trees with the same settings lose 0.018 / 0.059 / 0.094 in R²: one stock's history is too short for a tree.");
  card(s, 8.0, 3.7, 4.7, 2.3, "New listing: COIN in April", "No training history. Wave 4: R² 0.34 / 0.30 / 0.28; Lasso: 0.28 / 0.26 / 0.19. The 5% stock dropout teaches trees to handle an unknown stock.");
}
{
  const s = slideWith("Blending: the simple equal average is hard to beat", "6. XGBoost", "Figure 6.3 and Section 6.3 of the simplified report.");
  figure(s, "xgb_ensemble_components_and_performance", 0.9, 1.3, 11.5, 2.654, "Ensemble components and blend variants");
  bullets(s, [["Eight ways to combine", "Lasso, Wave 3 and Wave 4: the equal average was best or within 0.0004 at every horizon."],
    ["Hindsight weights add only 0.0007–0.0011:", "the value is in mixing model families, so Blend-3 (equal thirds) was frozen for July."]], 0.9, 5.75, 11.5, 1.1, 14);
}

// ================= 7. Classification =================
pres.addSection({ title: "7. Classification" });
{
  const s = slideWith("AdaBoost ranks worse than the simple benchmark", "7. Classification", "Table 7.1 of the simplified report (March–June, all 17 stocks, rows AdaBoost could score: 75–86%).");
  const models = ["Benchmark", "Lasso", "Wave 3", "Wave 4", "Blend-3", "AdaBoost"];
  s.addChart(pres.charts.BAR, [
    { name: "H = 5", labels: models, values: [0.293, 0.438, 0.454, 0.455, 0.455, 0.228] },
    { name: "H = 15", labels: models, values: [0.470, 0.611, 0.612, 0.611, 0.619, 0.345] },
    { name: "H = 30", labels: models, values: [0.594, 0.687, 0.680, 0.686, 0.692, 0.448] },
  ], {
    x: 0.6, y: 1.35, w: 8.2, h: 5.4, barDir: "col", barGrouping: "clustered", chartColors: SERIES.slice(0, 3),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Top-10% classification: PR-AUC (higher is better)", ...chartText, objectName: "chart-adaboost",
  });
  bullets(s, [["Task:", "flag minutes whose future volatility will be in the stock's top 10% (threshold set on training data)."],
    ["AdaBoost:", "50 depth-1 trees per stock, horizon and fold, untuned."],
    ["Result:", "worse than the benchmark at every horizon; regression-based probabilities rank best."]], 9.1, 1.5, 3.7, 5.0, 15);
}

// ================= 8. Evaluation =================
pres.addSection({ title: "8. July Evaluation" });
{
  const s = slideWith("July lockbox: all models far ahead of the benchmark", "8. July Evaluation", "Table 8.1 of the simplified report (official single pass; 100,965 / 95,665 / 87,715 rows on 21 trading days).");
  table(s, ["Model", "R² H=5", "H=15", "H=30", "RMSE H=5", "H=15", "H=30", "MZ H=5", "H=15", "H=30"], [
    ["Benchmark", "0.000", "0.000", "0.000", "0.864", "0.432", "0.312", "0.45", "0.60", "0.63"],
    ["Lasso", "0.420", "0.400", "0.400", "0.647", "0.330", "0.241", "1.04", "1.02", "1.05"],
    ["Wave 3", "0.423", "0.411", "0.417", "0.646", "0.327", "0.238", "1.04", "1.05", "1.07"],
    ["Wave 4", "0.425", "0.410", "0.417", "0.644", "0.328", "0.238", "1.06", "1.05", "1.08"],
    ["Blend-3", "0.426", "0.413", "0.420", "0.644", "0.327", "0.237", "1.06", "1.05", "1.08"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [1.9, 1.15, 1.1, 1.1, 1.25, 1.1, 1.1, 1.1, 1.1, 1.2], fontSize: 14, boldRows: [4], name: "table-8-1" });
  caption(s, "Table 8.1. July 2021, equal-weight R², RMSE (log scale) and Mincer–Zarnowitz slope (1 = well scaled). Full table with MAE, QLIKE and rank correlation in the report.", 0.6, 4.0, 12.1);
  card(s, 0.6, 4.75, 3.85, 1.8, "Blend-3 best everywhere", "Its lead over the Lasso is significant at all three horizons.");
  card(s, 4.72, 4.75, 3.85, 1.8, "Close to validation", "Blend-3: −0.024 / +0.010 / +0.007 against March–June; no sign of overfitting.");
  card(s, 8.85, 4.75, 3.85, 1.8, "All 17 stocks positive", "Every learned model beats the benchmark on every stock (p ≤ 0.0004).");
}
{
  const s = slideWith("Untuned XGBoost in July, and significance tests", "8. July Evaluation", "Tables 8.2 and 8.3 of the simplified report. The untuned model was scored once before tuning, on the earlier feature version; only pooled R² was recorded.");
  table(s, ["H", "Untuned", "Lasso", "Wave 3", "Wave 4", "Blend-3"], [
    ["5", "0.470", "0.465", "0.470", "0.472", "0.473"], ["15", "0.437", "0.445", "0.449", "0.450", "0.452"], ["30", "0.399", "0.413", "0.426", "0.424", "0.429"],
  ], { x: 0.6, y: 1.5, w: 5.7, colW: [0.6, 1.25, 0.95, 0.95, 0.95, 1.0], fontSize: 14, name: "table-8-2" });
  caption(s, "Table 8.2. July pooled R² (all rows together), same July rows. Tuning matters most at 15 and 30 minutes.", 0.6, 3.1, 5.6, 0.6);
  table(s, ["H", "Comparison", "Δ R²", "p", "Stocks won"], [
    ["5", "Blend-3 vs Lasso", "+0.0061", "0.014", "13"], ["5", "Blend-3 vs Wave 4", "+0.0008", "0.250", "9"], ["5", "Wave 4 vs Lasso", "+0.0053", "0.061", "13"],
    ["15", "Blend-3 vs Lasso", "+0.0126", "0.022", "16"], ["15", "Blend-3 vs Wave 4", "+0.0031", "0.003", "10"], ["15", "Wave 4 vs Lasso", "+0.0095", "0.110", "14"],
    ["30", "Blend-3 vs Lasso", "+0.0196", "0.026", "15"], ["30", "Blend-3 vs Wave 4", "+0.0025", "0.048", "11"], ["30", "Wave 4 vs Lasso", "+0.0170", "0.077", "14"],
  ], { x: 6.6, y: 1.5, w: 6.1, colW: [0.6, 2.2, 1.1, 0.9, 1.3], fontSize: 13, name: "table-8-3" });
  caption(s, "Table 8.3. July Diebold–Mariano tests (20 degrees of freedom), not adjusted for multiple comparisons.", 6.6, 5.6, 6.1, 0.6);
}
{
  const s = slideWith("July by time of day and by volatility regime", "8. July Evaluation", "Tables 8.5–8.7 of the simplified report.");
  table(s, ["H", "Window", "Blend-3", "Lasso", "Wave 4"], [
    ["5", "Open", "0.445", "0.433", "0.445"], ["5", "Midday", "0.457", "0.449", "0.457"], ["5", "Close", "0.324", "0.323", "0.320"],
    ["15", "Open", "0.497", "0.483", "0.489"], ["15", "Midday", "0.407", "0.395", "0.405"], ["15", "Close", "0.405", "0.390", "0.400"],
    ["30", "Open", "0.655", "0.643", "0.649"], ["30", "Midday", "0.390", "0.368", "0.390"], ["30", "Close", "0.358", "0.347", "0.344"],
  ], { x: 0.6, y: 1.4, w: 5.6, colW: [0.6, 1.4, 1.2, 1.2, 1.2], fontSize: 13, name: "table-8-6" });
  caption(s, "Table 8.6. July R² by time of day: the close is hardest for every model.", 0.6, 5.55, 5.6);
  table(s, ["H", "Calm", "Normal", "Turbulent"], [
    ["5", "−0.030", "+0.014", "+0.033"], ["15", "−0.034", "+0.005", "+0.029"], ["30", "−0.044", "−0.002", "+0.027"],
  ], { x: 6.6, y: 1.4, w: 6.1, colW: [0.7, 1.8, 1.8, 1.8], fontSize: 14, name: "table-8-7" });
  caption(s, "Table 8.7. Blend-3 mean error (actual − forecast) by July volatility regime: over-predicts calm days, under-predicts turbulent ones.", 6.6, 2.95, 6.1, 0.6);
  card(s, 6.6, 3.75, 6.1, 2.3, "By stock (Table 8.5)", "All 17 stocks positive (Blend-3: 0.12–0.49 at 5 minutes). NET is weakest; NET, AMZN, TSLA and USX have only 8 July days. TGP and USX fit well in relative terms but have very large absolute errors.", { bodySize: 14 });
}
{
  const s = slideWith("July classification: good ranking, few flags", "8. July Evaluation", "Table 8.4 of the simplified report (base rates 0.054 / 0.038 / 0.024).");
  table(s, ["H", "Model", "PR-AUC", "Recall", "Precision", "Flag rate", "Brier"], [
    ["5", "Benchmark", "0.328", "0.406", "0.350", "0.063", "—"], ["5", "Wave 4", "0.441", "0.176", "0.672", "0.014", "0.049"], ["5", "Blend-3", "0.435", "0.171", "0.680", "0.014", "0.049"],
    ["15", "Benchmark", "0.368", "0.564", "0.351", "0.061", "—"], ["15", "Wave 3", "0.469", "0.224", "0.662", "0.013", "0.027"], ["15", "Blend-3", "0.465", "0.213", "0.664", "0.012", "0.027"],
    ["30", "Benchmark", "0.358", "0.633", "0.258", "0.059", "—"], ["30", "Wave 4", "0.485", "0.206", "0.812", "0.006", "0.017"], ["30", "Blend-3", "0.482", "0.193", "0.823", "0.006", "0.017"],
  ], { x: 0.6, y: 1.4, w: 7.8, colW: [0.6, 1.6, 1.1, 1.1, 1.2, 1.1, 1.1], fontSize: 13, name: "table-8-4" });
  caption(s, "Table 8.4. Regression forecasts turned into probabilities, flagged at p ≥ 0.5 (Lasso rows in the report).", 0.6, 5.55, 7.8);
  bullets(s, [["Ranking:", "PR-AUC 0.08–0.13 above the benchmark."], ["Flags:", "only 0.5–1.5% of minutes, at precision 0.66–0.82."],
    ["Next step:", "recalibrate the probabilities (S-shaped calibration)."]], 8.8, 1.5, 3.9, 4.5, 15);
}
{
  const s = slideWith("Answers in detail (1/2)", "8. July Evaluation", "Section 8.3 of the simplified report, questions 1–3.");
  card(s, 0.6, 1.4, 3.9, 5.2, "Q1 · Horizon", "Benchmark July RMSE 0.864 → 0.432 → 0.312 and rank correlation 0.47 → 0.71: longer horizons are easier. Blend-3 R² is nearly flat (0.426 / 0.413 / 0.420). Five-minute volatility is mostly noise, so the model adds most there.");
  card(s, 4.7, 1.4, 3.9, 5.2, "Q2 · Quote data", "Removing spreads raises the Lasso's error by 0.48 / 1.46 / 1.73%. Midpoint volatility adds unique value; order-flow imbalance adds 0.00%. XGBoost: quotes won 9/9, 6/9, 9/9 tests.");
  card(s, 8.8, 1.4, 3.9, 5.2, "Q3 · Pooling", "Lasso pooled with stock effects 0.439 / 0.388 / 0.401 vs 0.438 / 0.376 / 0.370 per stock. Per-stock trees lose 0.018 / 0.059 / 0.094. Shared dynamics are estimated on 17× more data.");
}
{
  const s = slideWith("Answers in detail (2/2)", "8. July Evaluation", "Section 8.3 of the simplified report, questions 4–6.");
  card(s, 0.6, 1.4, 3.9, 5.2, "Q4 · Linear vs trees", "March–June: Wave 4 beats the Lasso by +0.011 at 5 and 15 minutes (significant) and ties at 30; gains are largest at the open and close. July agrees (+0.005 / +0.010 / +0.017) but is not significant. Blend-3 beats the Lasso in both periods.");
  card(s, 4.7, 1.4, 3.9, 5.2, "Q5 · New stocks", "Leaving a stock out costs 0.007–0.013 in R² (0.002–0.005 with its past averages); every held-out stock beats the benchmark. April COIN: Wave 4 0.34 / 0.30 / 0.28 vs Lasso 0.28 / 0.26 / 0.19.");
  card(s, 8.8, 1.4, 3.9, 5.2, "Q6 · Practice", "Refresh features intraday (79% of R² kept with 15-minute-old data). Add a regime adjustment: turbulent days are under-predicted. Wider bands for TGP and USX. Recalibrate flags. One 2021 regime, 21 July days.");
}
{
  const s = slideWith("Final ensemble: Blend-4 with zero-shot Chronos-3", "8. July Evaluation", "Section 8.4, Table 8.8 and Figure 8.1 of the simplified report. Chronos-3 model: amazon/chronos-3-small, chronos-forecasting 3.0.0.");
  bullets(s, [["Chronos-3 small", "(amazon/chronos-3-small, 156M parameters): pretrained, used zero-shot, never trained on our data."],
    ["Inputs:", "each stock's recent log volatility (up to 385 points on an every-H-minutes grid) plus six of our features; median forecast."],
    ["Blend-4 =", "0.95 × Blend-3 + 0.05 × Chronos-3."],
    ["Caveats:", "settings screened on March–June; July scored after the official pass; pretraining data may include 2021."]], 0.6, 1.35, 5.7, 3.4, 14);
  figure(s, "eval_chronos_blend_gain", 6.6, 1.4, 6.1, 2.832, "Blend-4 gain over Blend-3 by horizon and month");
  caption(s, "Figure 8.1. Gain by horizon (left; July hatched) and by month (right).", 6.6, 3.62, 6.1, 0.35);
  table(s, ["H", "March–June gain", "95% interval", "July gain (after the official pass)", "95% interval"], [
    ["5", "+0.0006", "+0.0004 to +0.0008", "+0.0022", "+0.0003 to +0.0046"],
    ["15", "+0.0023", "+0.0019 to +0.0027", "+0.0012", "+0.0003 to +0.0023"],
    ["30", "+0.0029", "+0.0024 to +0.0036", "+0.0019", "+0.0008 to +0.0031"],
  ], { x: 0.6, y: 4.6, w: 12.1, colW: [0.8, 2.3, 2.9, 3.2, 2.9], fontSize: 14, name: "table-8-8" });
  caption(s, "Table 8.8. Gain of Blend-4 over Blend-3 (equal-weight R²); intervals resample whole trading days. Levels for every model: Table 1.2.", 0.6, 6.1, 12.1);
}

// ================= 10. Closing =================
pres.addSection({ title: "10. Team & References" });
{
  const s = slideWith("Limitations and next steps", "10. Team & References", "Sections 5.5 and 8.3 of the simplified report.");
  const items = [
    ["One regime, short test", "Six months of 2021; 21 July days, 8 for four stocks."],
    ["Turbulent days", "Every model under-reacts; add a market-regime adjustment."],
    ["The close", "All models over-predict the last hour in July."],
    ["Illiquid stocks", "TGP and USX dominate absolute errors; widen bands."],
    ["Calibration", "Recalibrate high-volatility probabilities; no trading profit claimed."],
    ["Blend-4 in July", "Computed after the official pass; reported as such."],
  ];
  items.forEach(([h, b], i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.65, 3.9, 2.45, h, b));
}
{
  const s = slideWith("Team contributions and AI use", "10. Team & References", "Section 10 of the simplified report; full AI statements in the full report, Section 10.");
  table(s, ["Member", "Main contribution", "AI tools used"], [
    ["Matthew", "Data cleaning; AdaBoost classifier; introduction", "ChatGPT"],
    ["Hao", "Pipeline and features; XGBoost tuning and blends; July evaluation; Blend-4; code administration and review", "Gemini Neon, Claude Opus 5.5, Devin SWE 2.1, Kimi K3.1 Pro, DeepSeek V4.1 Flash"],
    ["Cheryl", "Linear-model diagnostics: feature importance, signal decay, Lasso validation", "Claude Code"],
    ["Myron", "Historical-volatility benchmark; OLS, Ridge and Lasso; the July Lasso pass", "Claude Code"],
    ["Adam", "Controlled untuned XGBoost comparison (18 configurations per horizon)", "OpenAI Codex"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [1.5, 6.4, 4.2], fontSize: 14, name: "table-10-1" });
  caption(s, "This simplified version and deck were condensed from the full report with Claude Opus 5.5 under Hao's direction.", 0.6, 5.6, 12.1);
}

// ================= 9. Appendix =================
pres.addSection({ title: "9. Appendix" });
{
  const s = slideWith("Appendix: checks and tests", "9. Appendix", "Section 9 of the simplified report (placeholder, to be finalized).");
  card(s, 0.6, 1.5, 3.9, 4.6, "No look-ahead", "Rebuilding the added features from data cut at two dates reproduces all 74.6 million earlier cells exactly. Tuning code refuses any July row.");
  card(s, 4.7, 1.5, 3.9, 4.6, "Honest selection", "Choices re-made with earlier months only; trees tuned on an inner time split; Diebold–Mariano tests on daily losses.");
  card(s, 8.8, 1.5, 3.9, 4.6, "Reproducibility", "Rebuilt data match the published data bit for bit; all 5,965 July table cells reproduce; refits reproduce the released forecasts.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
