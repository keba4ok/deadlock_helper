// Where the souls at 10:00 came from (stacked bars by source) + 0–9:00 lane soul extraction waterfall.
import { day, h, heroIcon, heroName, pct, souls, stamp } from "../ui.js";

// Categorical colours, in this order. Lane trooper souls are kept as one combined bar so melee
// auto-confirms (which credit 100% to gold_lane_creep) never masquerade as "missing orbs", and
// lane deficits aren't split in half when identifying the biggest gap.
const GROUPS = [
  ["troopers", "Lane troopers", "#d07a12"],
  ["jungle", "Jungle", "#4a9e5c"],
  ["heroes", "Kills and assists", "#a874d1"],
  ["objectives", "Objectives and breakables", "#c9564e"],
  ["other", "Denies and other", "#a39327"],
];

const groupVal = (v, k) => (k === "troopers" ? (v.lasthits ?? 0) + (v.orbs ?? 0) : (v[k] ?? 0));

export function economyWindow(econ, { tierName = null, title = "Where the souls you earned by 10:00 came from", note = null } = {}) {
  if (!econ?.you) return null;
  const rows = [["You", econ.you, true], ["Your level", econ.level], [tierName ?? "Next tier", tierName ? econ.tier : null], ["Top players", econ.top]]
    .filter(([, v]) => v);
  const total = (v) => GROUPS.reduce((a, [k]) => a + groupVal(v, k), 0);
  const max = Math.max(...rows.map(([, v]) => total(v)));
  const target = econ.tier ?? econ.level ?? econ.top;
  const targetName = econ.tier ? tierName : econ.level ? "players at your level" : "top players";
  const gaps = target ? GROUPS.map(([k, label]) => [label, groupVal(target, k) - groupVal(econ.you, k)]).sort((a, b) => b[1] - a[1]) : [];
  const biggest = gaps.find(([, d]) => d > 150);

  const tip = (v, k, label) => {
    if (k === "troopers") {
      return `${label}: ${souls(groupVal(v, k))} souls (${souls(v.lasthits ?? 0)} ground orbs & melee, ${souls(v.orbs ?? 0)} floating orbs)`;
    }
    return `${label}: ${souls(groupVal(v, k))} souls`;
  };

  const bar = (v) => h("div", { class: "eco-bar", style: { width: `${(total(v) / max) * 100}%` } },
    GROUPS.map(([k, label, color]) => {
      const val = groupVal(v, k);
      const w = val / total(v) * 100;
      return w > 0 ? h("span", { style: { width: `${w}%`, background: color }, "data-tip": tip(v, k, label) },
        w >= 11 ? souls(val) : "") : null;
    }));

  const fact = (label, val, ref, fmt, { lowerBetter = false, neutral = false } = {}) => {
    if (val == null) return null;
    const worse = !neutral && ref != null && (lowerBetter ? val > ref * 1.1 : val < ref * 0.9);
    return h("div", { class: "eco-fact" }, h("span", {}, label), h("b", { class: worse ? "behind" : "" }, fmt(val)),
      ref != null ? h("small", {}, `${targetName} ${fmt(ref)}`) : null);
  };

  const yTroop = groupVal(econ.you, "troopers");
  const tTroop = target ? groupVal(target, "troopers") : null;

  return h("section", { class: "window economy" },
    h("header", { class: "window-title" }, h("h2", {}, title), h("small", {}, econ.games ? `median of your last ${econ.games} games` : "this game")),
    h("div", { class: "window-body" },
      biggest ? h("p", { class: "eco-lead" }, `Biggest difference from ${targetName}: `, h("b", {}, biggest[0].toLowerCase()),
        `, about ${souls(biggest[1])} fewer souls by 10:00.`) : null,
      h("div", { class: "legend eco-legend" }, GROUPS.map(([, label, color]) => h("span", {}, h("i", { style: { background: color } }), label))),
      h("div", { class: "eco-rows" }, rows.map(([name, v, me]) => h("div", { class: `eco-row${me ? " me" : ""}` },
        h("span", { class: "eco-name" }, name), h("span", { class: "eco-total" }, souls(total(v))), h("div", { class: "eco-track" }, bar(v))))),
      h("div", { class: "eco-facts" },
        fact("Lane trooper souls by 10:00", yTroop, tTroop, (x) => souls(x)),
        h("div", { class: "eco-fact", "data-tip": "The match data counts ground orbs together with melee kills, and all floating orbs you secured separately." },
          h("span", {}, "Ground orbs and melee · floating orbs"),
          h("b", {}, `${souls(econ.you.lasthits)} · ${souls(econ.you.orbs)}`),
          target?.lasthits != null ? h("small", {}, `${targetName} ${souls(target.lasthits)} · ${souls(target.orbs)}`) : null),
        fact("Souls lost on death by 10:00", econ.you.lost, target?.lost, (x) => souls(x), { lowerBetter: true })),
      h("p", { class: "small muted", style: { marginTop: "0.8rem" } }, note ? `${note} ` : "",
        "Souls earned only: \"souls at 10:00\" elsewhere is net worth, which also counts the 600 every player starts with and a few small sources.")));
}

// ------------------------------------------------------------------ 0–9:00 lane extraction waterfall
const signed = (v) => {
  if (v == null) return "–";
  const r = Math.round(v);
  return r > 0 ? `+${r.toLocaleString()}` : r < 0 ? `−${Math.abs(r).toLocaleString()}` : "0";
};

// Modeled waterfall deltas have ~±1 wave (±220 souls) uncertainty: round to 10s and prefix "~"
// so estimated buckets don't look like exact Valve accounting. Signed steps carry no "~" (it reads as a
// second minus: "~−150"); the line above them says they are estimates.
const approx = (v) => {
  if (v == null) return "–";
  const r = Math.round(v / 10) * 10;
  return r === 0 ? "0" : `~${r.toLocaleString()}`;
};
const approxSigned = (v) => {
  if (v == null) return "–";
  const r = Math.round(v / 10) * 10;
  return r > 0 ? `+${r.toLocaleString()}` : r < 0 ? `−${Math.abs(r).toLocaleString()}` : "0";
};

export function laneExtractionWindow(le, { account = null, meta = null, title = "Lane souls you collected (0–9:00)" } = {}) {
  if (!le || le.actual == null || !le.baseline) return null;
  const multi = Boolean(le.games && le.per_game?.length);
  // Overview uses means inside the waterfall so baseline + deltas == actual to the soul;
  // headline KPIs use medians (robust to single outlier games).
  const wf = multi && le.means ? le.means : le;

  const steps = [
    { label: "Dead, and the way back", val: -(wf.loss_dead ?? 0), color: "#c9564e", tip: "Respawn timer plus base exit and zipline ride back to the wave (stops once you reach wave range or detour into jungle)." },
    { label: "Trip to base", val: -(wf.loss_base ?? 0), color: "#b86c36", tip: "Voluntary trip to base while alive (heal/shop) plus the zipline ride back to the wave." },
    { label: "Jungle or roaming", val: -(wf.loss_away ?? 0), color: "#d07a12", tip: "Alive outside the lane corridor (>42 m from zipline), excluding base recalls and post-death returns." },
    { label: "In lane, far from the wave", val: -(wf.loss_too_far ?? 0), color: "#7b84b8", tip: "Inside the lane corridor, but far from the active wave front (zoned back or passive under Guardian; excludes death/base zipline returns)." },
    { label: "Lane shared with fewer or more", val: wf.share_shift ?? 0, color: (wf.share_shift ?? 0) >= 0 ? "#4a9e5c" : "#c9564e", tip: "Positive when your lane partner was away (100% solo share instead of 54%); negative when 3+ allies crowded the lane." },
    { label: "Denied by lane opponents", val: -(wf.loss_deny ?? 0), color: "#b8405e", tip: "Estimated floating-orb souls your lane opponents denied, split per player." },
    { label: "Not explained", val: wf.residual ?? 0, color: "#6f7c78", tip: "Unexplained gap: expired ground orbs, leaving between discrete 30 s waves, wave boundary timing, or comeback bonus." },
  ];

  // Running cumulative cascade coordinates so every bar starts where the previous one ended.
  let cur = wf.baseline;
  const bars = [];
  let maxVal = Math.max(wf.baseline, wf.actual);
  for (const s of steps) {
    const next = cur + s.val;
    const lo = Math.min(cur, next);
    const hi = Math.max(cur, next);
    maxVal = Math.max(maxVal, hi);
    bars.push({ ...s, lo: Math.max(0, lo), hi: Math.max(0, hi) });
    cur = next;
  }
  const scale = Math.max(maxVal, 1);

  const wfRow = (label, valText, { lo = 0, hi = 0, color = "#d07a12", bold = false, cls = "", tip = null } = {}) =>
    h("div", { class: `le-row${bold ? " bold" : ""}`, "data-tip": tip },
      h("span", { class: "le-name" }, label),
      h("span", { class: `le-val ${cls}` }, valText),
      h("div", { class: "le-track" },
        h("span", { class: "le-bar", style: { left: `${(lo / scale) * 100}%`, width: `${Math.max(((hi - lo) / scale) * 100, hi > lo ? 0.8 : 0)}%`, background: color } })));

  const vsCls = le.vs_opp == null ? "" : le.vs_opp < -150 ? "behind" : le.vs_opp > 150 ? "ahead" : "";
  const gGap = le.ground_gap_lb ?? 0;
  const mLb = le.melee_lb ?? 0;
  const oppDen = le.opp_denies ?? 0;
  const myDen = le.my_denies ?? 0;

  // Per-game table on Overview so the player can inspect every individual lane.
  const table = multi ? h("details", { class: "le-games" },
    h("summary", {}, `Game by game (${le.per_game.length})`),
    h("div", { class: "table-scroll ov-panel", style: { marginTop: "0.6rem" } },
      h("table", { class: "ov-table le-table" },
        h("thead", {}, h("tr", {},
          ["Game", "Result", "Collected", "Share", "Vs lane", "Dead", "Base", "Roaming", "Far", "Sharing", "Denied", "Ground missed"].map((c, i) =>
            h("th", { class: i >= 2 ? "num" : null }, c)))),
        h("tbody", {}, le.per_game.map((g) => {
          const href = account != null ? `#/review/${g.match_id}/${account}` : null;
          const heroCell = h("span", { class: "ov-hero" },
            meta ? heroIcon(meta, g.hero_id, { small: true }) : null,
            meta ? heroName(meta, g.hero_id) : `#${g.hero_id}`,
            g.start_time ? h("small", { class: "muted" }, ` ${day(g.start_time)}`) : null);
          return h("tr", {},
            h("td", {}, href ? h("a", { href }, heroCell) : heroCell),
            h("td", {}, stamp(g.won ? "W" : "L", { won: g.won })),
            h("td", { class: "num" }, Math.round(g.actual).toLocaleString()),
            h("td", { class: `num${g.extraction < 0.85 ? " le-neg" : g.extraction >= 0.98 ? " le-pos" : ""}` }, pct(g.extraction)),
            h("td", { class: `num${(g.vs_opp ?? 0) < -150 ? " le-neg" : (g.vs_opp ?? 0) > 150 ? " le-pos" : ""}` }, signed(g.vs_opp)),
            h("td", { class: "num muted" }, approxSigned(-(g.loss_dead ?? 0))),
            h("td", { class: "num muted" }, approxSigned(-(g.loss_base ?? 0))),
            h("td", { class: "num muted" }, approxSigned(-(g.loss_away ?? 0))),
            h("td", { class: "num muted" }, approxSigned(-(g.loss_too_far ?? 0))),
            h("td", { class: `num${g.share_shift > 15 ? " le-pos" : g.share_shift < -15 ? " le-neg" : " muted"}` }, approxSigned(g.share_shift)),
            h("td", { class: `num${g.loss_deny >= 200 ? " le-neg" : " muted"}` }, approxSigned(-(g.loss_deny ?? 0))),
            h("td", { class: `num${g.ground_gap_lb >= 100 ? " le-neg" : " muted"}` }, g.ground_gap_lb >= 20 ? `≥ ${Math.round(g.ground_gap_lb / 10) * 10}` : "–"));
        }))))) : null;

  return h("section", { class: "window economy lane-extraction" },
    h("header", { class: "window-title" },
      h("h2", {}, title),
      h("small", {}, multi ? `your last ${le.games} games` : "this game")),
    h("div", { class: "window-body" },
      h("div", { class: "eco-facts", style: { marginTop: 0, paddingTop: 0, borderTop: "none", marginBottom: "1.1rem" } },
        h("div", { class: "eco-fact" },
          h("span", {}, multi ? "Lane souls collected, median" : "Lane souls collected"),
          h("b", { class: le.extraction < 0.85 ? "behind" : "" }, pct(le.extraction)),
          h("small", {}, `${Math.round(le.actual).toLocaleString()} of ${approx(le.baseline)} for a full 2v2 lane`)),
        le.duo_extraction != null ? h("div", { class: "eco-fact" },
          h("span", {}, "You and your partner"),
          h("b", { class: le.duo_extraction < 0.85 ? "behind" : "" }, pct(le.duo_extraction)),
          h("small", {}, "of what the lane gives two players")) : null,
        le.vs_opp != null ? h("div", { class: "eco-fact" },
          h("span", {}, "Against your lane opponents"),
          h("b", { class: vsCls }, signed(le.vs_opp)),
          h("small", {}, "trooper souls only")) : null,
        h("div", { class: "eco-fact" },
          h("span", {}, "Orbs they denied"),
          h("b", { class: oppDen >= 5 ? "behind" : "" }, multi ? oppDen.toFixed(1) : String(Math.round(oppDen))),
          h("small", {}, `${approxSigned(-(le.loss_deny ?? 0))} souls · your denies ${multi ? myDen.toFixed(1) : Math.round(myDen)}`)),
        gGap >= 50 ? h("div", { class: "eco-fact", "data-tip": "Provable lower bound: (floating orbs + deny loss) − ground/melee souls. Positive only when ground orbs went uncollected." },
          h("span", {}, "Ground orbs missed, at least"),
          h("b", { class: "behind" }, `≥ ${Math.round(gGap / 10) * 10}`),
          h("small", {}, "souls left on the ground"))
          : mLb >= 150 ? h("div", { class: "eco-fact", "data-tip": "Provable lower bound on duo melee/Rake auto-confirmed trooper souls: (ground/melee − floating) − deny loss." },
            h("span", {}, "From melee kills, at least"),
            h("b", {}, `≥ ${Math.round(mLb / 10) * 10}`),
            h("small", {}, "souls nobody could deny")) : null),
      h("p", { class: "small muted", style: { margin: "0 0 0.55rem" } },
        "Where the rest went, estimated from positions each second and enemy denies (give or take one wave, about 220 souls):"),
      h("div", { class: "le-wf" },
        wfRow("Every wave, shared by two", approx(wf.baseline), { lo: 0, hi: wf.baseline, color: "#9e884d", bold: true, tip: "Continuous model: 4 troopers every 30 s from 0:40 to 9:00 × (100 + 2/min) × 54% duo share (±1 wave boundary jitter)." }),
        ...bars.map((b) => wfRow(b.label, approxSigned(b.val), {
          lo: b.lo, hi: b.hi, color: b.color,
          cls: b.val > 15 ? "le-pos" : b.val < -15 ? "le-neg" : "muted", tip: b.tip,
        })),
        wfRow(multi ? "You collected (average)" : "You collected", Math.round(wf.actual).toLocaleString(), { lo: 0, hi: wf.actual, color: "#d07a12", bold: true, tip: `${Math.round(wf.ground_melee ?? 0).toLocaleString()} ground/melee + ${Math.round(wf.floating ?? 0).toLocaleString()} floating orbs.` })),
      table,
      h("p", { class: "small muted", style: { marginTop: "0.85rem" } },
        "Souls collected and denies are exact, from the match data at 9:00. The steps between are estimates; ",
        "\"Not explained\" is what they can't separate: timing between waves, comeback souls, ground orbs left behind.")));
}
