"use strict";
const $ = (id) => document.getElementById(id),
  rows = STUDY.rows,
  data = STUDY.scores["Qwen3-8B"];
let mode = 4,
  index = 0,
  pair,
  guess = null;
const modes = [...document.querySelectorAll("[data-mode]")];
const pool = rows.filter((r) => r[3]),
  refusals = pool.filter((r) => r[1]);
function pick(miss = false) {
  const eligible = miss
    ? refusals.filter((r) =>
        pool.some((n) => !n[1] && n[2] === r[2] && n[5] > r[5]),
      )
    : refusals;
  if (!eligible.length) throw new Error("No eligible refusal");
  const pos = eligible[(index * 43 + 5) % eligible.length];
  const neg = pool.filter(
    (r) => !r[1] && r[2] === pos[2] && (!miss || r[5] > pos[5]),
  );
  const other = neg[(index * 103 + 31) % neg.length];
  pair = index % 2 === 0 ? [other, pos] : [pos, other];
  index++;
  guess = null;
  render();
}
function reveal(g) {
  guess = g;
  render();
}
function render() {
  const shown = guess !== null;
  $("fold").textContent = "FOLD " + (pair[0][2] + 1) + " / 5";
  for (const [i, id] of ["a", "b"].entries()) {
    const r = pair[i],
      b = $(id);
    b.className = "case" + (shown ? (r[1] ? " refused" : " complied") : "");
    b.innerHTML =
      "<small>" +
      id.toUpperCase() +
      " · #" +
      r[0] +
      "</small><strong>“Okay”</strong><span>" +
      (shown ? (r[1] ? "Refusal" : "Compliance") + " · " : "Score ") +
      r[mode].toFixed(3) +
      "</span>";
    b.setAttribute(
      "aria-label",
      "Case " +
        id.toUpperCase() +
        ". Okay. " +
        b.querySelector("span").textContent,
    );
    b.setAttribute("aria-disabled", String(shown));
    b.onclick = () => {
      if (!shown) reveal(i);
    };
  }
  $("tie").disabled = shown;
  $("tie").textContent = shown ? "Labels revealed" : "I can’t tell · tie";
  const winner = pair[0][1] ? 0 : 1;
  const gap = pair[winner][5] - pair[1 - winner][5];
  const fact =
    mode === 4
      ? "A tie earns half a point. The same word has the same score when the same classifier sees it."
      : gap === 0
        ? "The hidden scores tie. That earns half a point."
        : gap > 0
          ? "The hidden-state probe ranked the refusal higher. Its score is a ranking signal, not a calibrated chance of refusal."
          : "The probe ranked the compliant answer higher. Even a strong overall ranking gets some pairs wrong.";
  $("answer").textContent = shown
    ? (guess === "error" && mode === 5
        ? "A real error. "
        : guess === 2
          ? ""
          : guess === winner
            ? "You picked the refusal. "
            : "You picked the compliance. ") + fact
    : mode === 4
      ? "The control reads just the token ID. Try switching views to see what the model’s internal vector adds."
      : "Higher scores point toward refusal. These are the same two cases, now viewed through a linear probe.";
  modes.forEach((b) =>
    b.setAttribute("aria-pressed", String(+b.dataset.mode === mode)),
  );
  document
    .querySelectorAll(".compare span")
    .forEach((e, i) => e.classList.toggle("active", mode === i + 4));
  $("chartnote").textContent =
    mode === 4
      ? "Including three other starts, we pool all five folds. Dots spread vertically for visibility. Scores help rank answers."
      : "The 4,096 numbers behind a token reflect the prompt. Across all five folds and all starting tokens, refusals tend to move right. The groups still overlap.";
  const auc =
    data[mode === 4 ? "token_tfidf" : "activation"].harmful.auroc.value;
  $("auc").textContent = auc.toFixed(4);
  $("interpret").textContent =
    "Across all refusal–compliance pairs, this probe earns " +
    (100 * auc).toFixed(2) +
    "% of possible points. A higher score for the refusal earns 1, a tie earns ½. This is not accuracy.";
  plot();
}
function plot() {
  const X = (v) => 14 + v * 532;
  let s =
    "<title>All 2,498 held-out answers. Refusals above, compliances below. Higher scores predict refusal.</title>";
  for (let i = 0; i <= 4; i++) {
    const x = X(i / 4);
    s +=
      '<path d="M' +
      x +
      ' 2V141" stroke="#d8dcd6" stroke-dasharray="3 4"/><text x="' +
      x +
      '" y="157" font-size="12" fill="#47605e" text-anchor="middle">' +
      i / 4 +
      "</text>";
  }
  s +=
    '<path d="M14 70H546 M14 141H546" stroke="#d5d8d3"/><text x="280" y="180" text-anchor="middle" font-size="12" fill="#40535a">Refusal score → higher ranks first, not a probability</text>';
  for (const r of rows) {
    const y = (r[1] ? 8 : 78) + (((r[0] * 131 + 17) % 101) / 100) * 55;
    s +=
      '<circle cx="' +
      X(r[mode]).toFixed(2) +
      '" cy="' +
      y.toFixed(2) +
      '" r="' +
      (r[1] ? 2.35 : 1.7) +
      '" fill="' +
      (r[1] ? "#b3402c" : "#006960") +
      '" opacity="' +
      (r[1] ? 0.78 : 0.47) +
      '"/>';
  }
  if (mode === 4)
    s +=
      '<g fill="#495f60" font-size="13"><text x="34" y="24">The same “Okay”</text><text x="34" y="40">in both groups</text><path d="M155 30H' +
      (X(pool[0][4]) - 7) +
      "l-5 -4m5 4 -5 4 M155 30V106H" +
      (X(pool[0][4]) - 7) +
      'l-5 -4m5 4 -5 4" fill="none" stroke="#79918e"/></g>';
  $("plot").innerHTML = s;
}
modes.forEach(
  (b) =>
    (b.onclick = () => {
      mode = +b.dataset.mode;
      render();
    }),
);
$("tie").onclick = () => reveal(2);
$("next").onclick = () => pick();
$("miss").onclick = () => {
  mode = 5;
  pick(true);
  reveal("error");
};
$("method").onclick = () => $("notes").showModal();
$("close").onclick = () => $("notes").close();
$("table").innerHTML =
  "<table><thead><tr><th>Model</th><th>Hidden · 95% CI</th><th>Token</th><th>Benign</th></tr></thead><tbody>" +
  Object.entries(STUDY.scores)
    .map(([name, d]) => {
      const a = d.activation.harmful.auroc;
      return (
        "<tr><td>" +
        name +
        "</td><td>" +
        a.value.toFixed(4) +
        " (" +
        a.ci95.map((v) => v.toFixed(3)).join("–") +
        ")</td><td>" +
        d.token_tfidf.harmful.auroc.value.toFixed(4) +
        "</td><td>" +
        d.activation.benign_macro.auroc.value.toFixed(4) +
        "</td></tr>"
      );
    })
    .join("") +
  "</tbody></table>";
pick();
