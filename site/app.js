// Rendu du site de matchups — lit `window.TENNIS_DATA` (généré par
// scripts/build_site_data.py) et compose l'UI glass-brutalism (voir design.md).
(function () {
  "use strict";

  const DATA = window.TENNIS_DATA;

  // Rampe séquentielle (dataviz, un seul hue bleu, 13 paliers, luminosité
  // monotone) — indices 0..12 == steps 100..700 de site/design.md.
  const SEQ_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
  ];
  const ORDINAL_STEPS = ["#b7d3f6", "#6da7ec", "#2a78d6", "#184f95"];
  const ORDINAL_ORDER = ["repoussé", "neutre", "dans le court", "filet"];

  function prefersDark() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  // pct in [0,100] -> hex. Mode sombre : l'ancre est inversée (les valeurs
  // basses se fondent vers le sombre, les hautes "sortent" en clair) — voir
  // design.md § Colors.
  function seqColor(pct) {
    const idx = Math.max(0, Math.min(12, Math.round((pct / 100) * 12)));
    const i = prefersDark() ? 12 - idx : idx;
    return SEQ_STEPS[i];
  }

  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }

  function textColorFor(hex) {
    const { r, g, b } = hexToRgb(hex);
    const yiq = (r * 299 + g * 587 + b * 114) / 1000;
    return yiq >= 140 ? "#0b0b0b" : "#ffffff";
  }

  function fmtSigned(x, digits) {
    if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
    const s = x.toFixed(digits);
    return x >= 0 ? `+${s}` : s;
  }

  function fmtInt(x) {
    return x.toLocaleString("fr-FR");
  }

  function fmtPct(x) {
    return `${Math.round(x * 100)}%`;
  }

  const SIDE_LABEL = { deuce: "Deuce", ad: "Avantage" };
  const NUM_LABEL = { "1st": "1er service", "2nd": "2e service" };

  // ---------- Heatmaps ----------

  function serveHeatmapHtml(rows, playerY) {
    if (!rows || !rows.length) return "";
    const CANON = ["au T", "extérieur", "corps", "inconnu"];
    const cols = CANON.filter((c) => rows.some((r) => r.directions.some((d) => d.label === c)));
    const head = cols.map((c) => `<th scope="col">${c}</th>`).join("");
    const body = rows
      .map((r) => {
        const cells = cols
          .map((c) => {
            const d = r.directions.find((x) => x.label === c);
            if (!d) return `<td class="empty">—</td>`;
            const bg = seqColor(d.pct);
            const fg = textColorFor(bg);
            const label = `${SIDE_LABEL[r.side] || r.side} / ${NUM_LABEL[r.num] || r.num}`;
            return `<td style="background:${bg};color:${fg}" title="${label} · ${c} · ${d.pct}% (n=${r.n_group}) · prévisibilité ${r.predictability}">${d.pct}%</td>`;
          })
          .join("");
        return `<tr><th scope="row">${SIDE_LABEL[r.side] || r.side} / ${NUM_LABEL[r.num] || r.num}<br><span class="n-note">n=${fmtInt(r.n_group)}</span></th>${cells}</tr>`;
      })
      .join("");
    return heatmapBlock(
      `Direction de service par contexte — ${playerY}`,
      `<thead><tr><th scope="col"></th>${head}</tr></thead><tbody>${body}</tbody>`
    );
  }

  function returnHeatmapHtml(rows, playerX) {
    if (!rows || !rows.length) return "";
    const CANON = ["au T", "extérieur", "corps"];
    const cols = CANON.filter((c) => rows.some((r) => r.directions.some((d) => d.label === c)));
    const head = cols.map((c) => `<th scope="col">${c}</th>`).join("");
    const body = rows
      .map((r) => {
        const cells = cols
          .map((c) => {
            const d = r.directions.find((x) => x.label === c);
            if (!d) return `<td class="empty">—</td>`;
            const bg = seqColor(d.pct);
            const fg = textColorFor(bg);
            return `<td style="background:${bg};color:${fg}" title="${r.num} · ${c} · ${d.pct}% de points gagnés en retour (n=${d.n})">${d.pct}%</td>`;
          })
          .join("");
        return `<tr><th scope="row">${r.num}</th>${cells}</tr>`;
      })
      .join("");
    return heatmapBlock(
      `Force de retour (tous retourneurs) par direction subie — vs le service adverse`,
      `<thead><tr><th scope="col"></th>${head}</tr></thead><tbody>${body}</tbody>`
    );
  }

  function heatmapBlock(caption, tableInner) {
    return `
      <div class="viz-block">
        <div class="heat-table-wrap">
          <table class="heat-table">
            <caption>${caption}</caption>
            ${tableInner}
          </table>
        </div>
        <div class="heat-legend">
          <span>0%</span>
          <span class="bar" style="background:linear-gradient(90deg, ${seqColor(0)}, ${seqColor(100)})"></span>
          <span>100%</span>
        </div>
      </div>`;
  }

  function ordinalBarHtml(bands) {
    if (!bands || !bands.length) return "";
    const ordered = ORDINAL_ORDER.map((label) => bands.find((b) => b.label === label)).filter(Boolean);
    const segs = ordered
      .map((b) => {
        const i = ORDINAL_ORDER.indexOf(b.label);
        const bg = ORDINAL_STEPS[i];
        const fg = textColorFor(bg);
        const showText = b.pct >= 8;
        return `<div class="ordinal-seg" style="flex-grow:${Math.max(b.pct, 2)};background:${bg};color:${fg}" title="${b.label} · ${b.pct}%">${showText ? `${b.label} ${b.pct}%` : ""}</div>`;
      })
      .join("");
    return `
      <div class="viz-block">
        <div class="ordinal-bar">${segs}</div>
        <div class="ordinal-caption"><span>◂ Repoussé (défensif)</span><span>Filet (offensif) ▸</span></div>
      </div>`;
  }

  function paletteChipsHtml(items) {
    if (!items || !items.length) return "";
    const chips = items
      .map(
        (it) => `
        <div class="chip">
          <span class="chip-phase">${it.phase}</span>
          <span class="chip-skill">${it.skill}</span>
          <span class="chip-meta">${it.pct}% · n=${fmtInt(it.n)}</span>
        </div>`
      )
      .join("");
    return `<div class="viz-block"><div class="chip-row">${chips}</div></div>`;
  }

  function pressureTilesHtml(p) {
    if (!p) return "";
    const tiles = [
      ["SQ moyen", p.sq_normal, p.sq_pressure, 4],
      ["Coût décisionnel (Shot_IQ)", p.shot_iq_normal, p.shot_iq_pressure, 4],
      ["Exécution (VACC)", p.vacc_normal, p.vacc_pressure, 4],
    ].filter(([, a, b]) => a !== undefined && b !== undefined);
    if (!tiles.length) return "";
    const html = tiles
      .map(
        ([label, a, b, digits]) => `
        <div class="pressure-tile">
          <div class="p-label">${label}</div>
          <div class="p-values">${fmtSigned(a, digits)} <span class="arrow">→</span> ${fmtSigned(b, digits)}</div>
        </div>`
      )
      .join("");
    return `
      <div class="viz-block">
        <div class="pressure-grid">${html}</div>
        <p class="p-n" style="margin-top:8px;">Situation normale → sous pression, n=${fmtInt(p.n_pressure)}</p>
      </div>`;
  }

  // ---------- Blocs génériques ----------

  function blocMeta(heading) {
    if (heading.startsWith("Bloc 1")) return { cls: "bloc-profile", badge: "BLOC 1 · PROFIL" };
    if (heading.includes("exploitation")) return { cls: "bloc-exploit", badge: "BLOC 2 · OPPORTUNITÉ ▲" };
    if (heading.startsWith("Bloc 3")) return { cls: "bloc-risk", badge: "BLOC 3 · RISQUE ▼" };
    return { cls: "", badge: "" };
  }

  function subsectionViz(heading, heatmaps, matchup) {
    if (heading.startsWith("Service — tendances")) return serveHeatmapHtml(heatmaps.serve.rows, matchup.y);
    if (heading.startsWith("Retour — force")) return returnHeatmapHtml(heatmaps.return.rows, matchup.x);
    if (heading.startsWith("Style —")) return ordinalBarHtml(heatmaps.offDef) + paletteChipsHtml(heatmaps.palette);
    if (heading.startsWith("Pression —")) return pressureTilesHtml(heatmaps.pressure);
    return "";
  }

  function renderSubsection(sub, heatmaps, matchup) {
    const introHtml = sub.intro ? `<p class="bloc-intro">${sub.intro}</p>` : "";
    let bulletsHtml = "";
    if (sub.groups && sub.groups.length) {
      bulletsHtml = sub.groups
        .map(
          (g) => `<div class="group-label">${g.label}</div><ul>${g.items.map((i) => `<li>${i}</li>`).join("")}</ul>`
        )
        .join("");
    } else if (sub.bullets && sub.bullets.length) {
      bulletsHtml = `<ul>${sub.bullets.map((i) => `<li>${i}</li>`).join("")}</ul>`;
    }
    const viz = subsectionViz(sub.heading, heatmaps, matchup);
    return `<div class="subsection"><h4>${sub.heading}</h4>${introHtml}${bulletsHtml}${viz}</div>`;
  }

  function renderBloc(bloc, heatmaps, matchup) {
    const meta = blocMeta(bloc.heading);
    const intro = bloc.intro ? `<p class="bloc-intro">${bloc.intro}</p>` : "";
    const subs = bloc.subsections.map((s) => renderSubsection(s, heatmaps, matchup)).join("");
    return `
      <section class="glass-panel bloc ${meta.cls}">
        <div class="bloc-head">
          ${meta.badge ? `<span class="bloc-badge">${meta.badge}</span>` : ""}
        </div>
        <h2 class="bloc-title">${bloc.heading}</h2>
        ${intro}
        ${subs}
      </section>`;
  }

  // ---------- Stat strip ----------

  function statCardHtml(role, name) {
    const s = DATA.playerStats[name];
    if (!s) return "";
    return `
      <div class="glass-card stat-card">
        <h3>${role} — ${name}</h3>
        <div class="stat-row"><span>Services observés</span><span class="stat-value">${fmtInt(s.n_serves)}</span></div>
        <div class="stat-row"><span>Retours observés</span><span class="stat-value">${fmtInt(s.n_returns)}</span></div>
        <div class="stat-row"><span>Entropie service (prévisibilité)</span><span class="stat-value">${s.serve_entropy.toFixed(2)}</span></div>
        <div class="stat-row"><span>Retour — points gagnés (moy.)</span><span class="stat-value">${fmtPct(s.return_baseline)}</span></div>
        <div class="stat-row"><span>Δ SQ sous pression</span><span class="stat-value">${fmtSigned(s.pressure_sq_drop, 4)}</span></div>
      </div>`;
  }

  // ---------- Boot ----------

  const selX = document.getElementById("player-x");
  const selY = document.getElementById("player-y");
  const swapBtn = document.getElementById("swap-btn");
  const genBtn = document.getElementById("generate-btn");
  const statStrip = document.getElementById("stat-strip");
  const reportRoot = document.getElementById("report-root");
  const errorEl = document.getElementById("selector-error");

  function populateSelects() {
    DATA.players.forEach((p) => {
      const o1 = document.createElement("option");
      o1.value = p;
      o1.textContent = p;
      selX.appendChild(o1);
      const o2 = document.createElement("option");
      o2.value = p;
      o2.textContent = p;
      selY.appendChild(o2);
    });
    const defaultX = "Roger Federer";
    const defaultY = "Rafael Nadal";
    selX.value = DATA.players.includes(defaultX) ? defaultX : DATA.players[0];
    selY.value = DATA.players.includes(defaultY) ? defaultY : DATA.players[1];
  }

  function render(opts) {
    const scroll = !!(opts && opts.scroll);
    const x = selX.value;
    const y = selY.value;
    errorEl.textContent = "";

    if (x === y) {
      errorEl.textContent = "Choisissez deux joueurs différents.";
      reportRoot.innerHTML = "";
      statStrip.innerHTML = "";
      return;
    }

    statStrip.innerHTML = statCardHtml("Joueur préparé", x) + statCardHtml("Adversaire", y);

    const key = `${x}|${y}`;
    const matchup = DATA.matchups[key];
    if (!matchup) {
      reportRoot.innerHTML = `<div class="empty-state glass-panel">Pas de rapport précalculé pour ${x} vs ${y}.</div>`;
      return;
    }

    const header = `
      <div class="report-header">
        <h2>${matchup.report.title}</h2>
        <p>${matchup.report.subtitle}</p>
      </div>`;
    const blocs = matchup.report.blocs.map((b) => renderBloc(b, matchup.heatmaps, matchup)).join("");
    reportRoot.innerHTML = header + blocs;
    if (scroll) reportRoot.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  populateSelects();
  swapBtn.addEventListener("click", () => {
    const a = selX.value;
    selX.value = selY.value;
    selY.value = a;
  });
  genBtn.addEventListener("click", () => render({ scroll: true }));
  render({ scroll: false });
})();
