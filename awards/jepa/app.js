"use strict";
const $ = (id) => document.getElementById(id),
  S = STUDY.summary,
  arms = ["standard", "residualpred"],
  names = { cifar10: "CIFAR-10", cifar100: "CIFAR-100", stl10: "STL-10" },
  colors = ["#305bbe", "#087751"];
const fmt = (n) => n.toFixed(2),
  sign = (n) => (n >= 0 ? "+" : "") + fmt(n),
  avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
let d = "cifar100",
  seed = null;
const pairs = () => STUDY.pairs.filter((p) => p.dataset === d);
const series = (arm, s) =>
  Array.from({ length: 10 }, (_, i) =>
    avg(
      STUDY.curves
        .filter(
          (x) =>
            x.arm === arm &&
            x.dataset === d &&
            (s === null || x.seed === s) &&
            x.epoch === (i + 1) * 10,
        )
        .map((x) => x.test_pct),
    ),
  );
$("count").textContent =
  STUDY.pairs.filter((x) => x.gain_pp > 0).length + " of " + STUDY.pairs.length;
function render() {
  const s = S[d];
  $("tabs").innerHTML = Object.keys(S)
    .map(
      (k) =>
        '<button class="tab" data-id="' +
        k +
        '" aria-pressed="' +
        (k === d) +
        '"><div>' +
        names[k] +
        "<b>" +
        sign(S[k].gain_pp.mean) +
        " pp</b></div><small>" +
        S[k].n +
        " pairs · epoch 100</small></button>",
    )
    .join("");
  document.querySelectorAll(".tab").forEach(
    (b) =>
      (b.onclick = () => {
        d = b.dataset.id;
        seed = null;
        render();
        document
          .querySelector('[data-id="' + d + '"]')
          .focus({ preventScroll: true });
      }),
  );
  $("comparison").innerHTML =
    "<table><thead><tr><th>Method</th><th>Paper</th><th>Modal</th></tr></thead><tbody>" +
    [...arms, "gain_pp"]
      .map(
        (k, i) =>
          "<tr><td>" +
          ["Standard", "ResidualPred", "Gain (pp)"][i] +
          "</td><td>" +
          (i === 2
            ? sign(s.paper.residualpred - s.paper.standard)
            : fmt(s.paper[k]) + "%") +
          "</td><td>" +
          (i === 2 ? sign : fmt)(s[k].mean) +
          " ± " +
          fmt(s[k].sd) +
          (i === 2 ? " pp" : "%") +
          "</td></tr>",
      )
      .join("") +
    "</tbody></table>";
  $("pairs").innerHTML = pairs()
    .map(
      (p) =>
        '<button class="row" data-s="' +
        p.seed +
        '" aria-pressed="' +
        (seed === p.seed) +
        '"><span>Seed ' +
        p.seed +
        "</span><span>" +
        fmt(p.standard) +
        " → " +
        fmt(p.residualpred) +
        "</span><b>" +
        sign(p.gain_pp) +
        " pp</b></button>",
    )
    .join("");
  document.querySelectorAll(".row").forEach(
    (b) =>
      (b.onclick = () => {
        let k = +b.dataset.s;
        seed = seed === k ? null : k;
        render();
        document
          .querySelector('[data-s="' + k + '"]')
          .focus({ preventScroll: true });
      }),
  );
  const p = pairs().find((x) => x.seed === seed);
  $("note").textContent = p
    ? "Mask sizes differed at " +
      p.different_mask_sizes.toLocaleString("en-US") +
      " of " +
      p.steps.toLocaleString("en-US") +
      " steps in this pair. " +
      (d === "stl10" && seed === 2 && STUDY.excluded.length
        ? "Patch locations were not logged. ResidualPred restarted after preemption."
        : "Patch locations were not logged.")
    : "Leave any one seed out and the mean gain ranges from " +
      sign(s.leave_one_out[0]) +
      " to " +
      sign(s.leave_one_out[1]) +
      " pp. Select a seed to inspect its curves and mask differences.";
  draw();
}
function draw() {
  const ep = +$("epoch").value,
    pos = ep / 10 - 1;
  const curves = arms.map((a) => series(a, seed)),
    all = STUDY.curves.filter((x) => x.dataset === d).map((x) => x.test_pct);
  const lo = Math.floor((Math.min(...all) - 1) / 5) * 5,
    hi = Math.ceil((Math.max(...all) + 1) / 5) * 5;
  const X = (i) => 47 + 65.6 * i,
    Y = (v) => 228 - (202 * (v - lo)) / (hi - lo);
  let g = "";
  const line = (arr, i, light) =>
    '<polyline points="' +
    arr.map((v, j) => X(j) + "," + Y(v)).join(" ") +
    '" fill="none" stroke="' +
    colors[i] +
    '" stroke-width="' +
    (light ? 1.5 : 3.5) +
    '" stroke-linejoin="round" stroke-dasharray="' +
    (i ? "none" : "8 5") +
    '" opacity="' +
    (light ? 0.3 : 1) +
    '"/>';
  for (let k = lo; k <= hi; k += 5)
    g +=
      '<path d="M47 ' +
      Y(k) +
      'H639" stroke="#e4e8eb"/><text x="35" y="' +
      (Y(k) + 5) +
      '" text-anchor="end">' +
      k +
      "</text>";
  for (let i = 0; i < 10; i++)
    g +=
      '<text x="' +
      X(i) +
      '" y="253" text-anchor="middle">' +
      (i + 1) * 10 +
      "</text>";
  g +=
    '<path d="M' +
    X(pos) +
    ' 12V228" stroke="#79888e" stroke-dasharray="3 4"/>';
  if ($("all").checked)
    for (const p of pairs())
      arms.forEach((a, i) => {
        g += line(series(a, p.seed), i, true);
      });
  curves.forEach((c, i) => {
    g += line(c, i, false);
    c.forEach((v, j) => {
      g +=
        '<circle cx="' +
        X(j) +
        '" cy="' +
        Y(v) +
        '" r="' +
        (j === pos ? 7 : 3.7) +
        '" fill="' +
        colors[i] +
        '" stroke="#fff" stroke-width="1.5"><title>' +
        arms[i] +
        " · epoch " +
        (j + 1) * 10 +
        " · " +
        fmt(v) +
        "%</title></circle>";
    });
  });
  $("lines").innerHTML = '<g font-size="15" fill="#53666e">' + g + "</g>";
  $("seed").textContent =
    seed === null ? "MEAN · " + pairs().length + " PAIRS" : "SEED " + seed;
  $("epochLabel").textContent = ep;
  const [a, b] = curves.map((c) => c[pos]);
  $("lines").setAttribute(
    "aria-label",
    names[d] +
      ", " +
      $("seed").textContent +
      ", epoch " +
      ep +
      ". Standard " +
      fmt(a) +
      "%, ResidualPred " +
      fmt(b) +
      "%.",
  );
  $("readout").innerHTML =
    '<span>Standard <b class="blue">' +
    fmt(a) +
    '%</b></span><span>ResidualPred <b class="green">' +
    fmt(b) +
    "%</b></span><span>Gain <b>" +
    sign(b - a) +
    " pp</b></span>";
}
$("epoch").oninput = draw;
$("all").onchange = draw;
$("reset").onclick = () => {
  $("epoch").value = 100;
  draw();
};
$("mean").onclick = () => {
  seed = null;
  render();
};
function modal(html) {
  $("body").innerHTML = html;
  $("notes").showModal();
}
$("how").onclick = () =>
  modal(
    '<h2>What does the probe measure?</h2><p>I-JEPA learns to predict representations of hidden image patches. Both predictors use residual blocks. ResidualPred gives each visible patch an initial preference for attending to itself and starts the feed-forward output layers at zero. This comparison changes both features together. The question is whether the resulting encoder carries more useful information about image classes.</p><p>We freeze the target encoder and train a linear classifier on its features for 50 epochs. Every point is a separate test measurement. Only epoch 100 determines the verdict. Lines connect observations ten epochs apart. Their vertical scales follow the selected dataset.</p><p>All seeds use ViT-Small and the same mask settings. Mask sizes sometimes differed. The logs cannot establish exact patch-by-patch replay. SD describes variation across the sampled seeds, not a confidence interval.</p><p>In the original panel, STL-10 seed 2 was preempted during epoch 84. The interrupted run is preserved and excluded. Its replacement restarted from epoch 1. Earlier COSMA checks remain separate. The training code flags low μ in both methods. We kept all completed runs and evaluated the specified probe regardless of the warning.</p><a href="results.json">Inspect the full comparison ↗</a>',
  );
$("replay").onclick = () =>
  modal(
    '<h2>Replay from evidence</h2><p>In a complete checkout, Python 3.11 or later can check every training step and rebuild the summaries without a GPU.</p><pre>python reproduce.py audit --out replay</pre><p>Fresh training needs Modal credentials, the three data archives or network access, and paid compute. See the README for requirements and cost.</p><a href="reproduce.py" download>Runner ↓</a> · <a href="runs.csv" download>Run manifest ↓</a>',
  );
$("close").onclick = () => $("notes").close();
render();
