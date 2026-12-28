// Heroes that suit how you play: your habits next to what's usual in your matches, the heroes they fit, one
// they don't, and how the heroes you already play are going (herofit.py).
import { clock, h, heroIcon, heroName } from "../ui.js";

const pc = (v) => `${Math.round(v * 100)}%`;
const share = (v) => (v < 0.1 ? `${(v * 100).toFixed(1)}%` : pc(v));
const count = (v) => (v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString());
const cap = (v) => Math.min(Math.max(v, 0.01), 0.99); // never "better than 100% of players"

// the server writes to "you"; on someone else's page it's "they"
const THEY = { You: "They", you: "they", Your: "Their", your: "their" };
const voice = (own) => (t) => (own ? t : t.replace(/\b(your|you)\b/gi, (w) => THEY[w] ?? w));

function habitPanel(title, rows, say) {
  const f = (r, v) => (r.unit === "share" ? share(v) : r.unit === "time" ? clock(v) : count(v));
  return h("section", { class: "ov-panel" }, h("h3", {}, title),
    rows.map((r) => h("div", { class: "fit-row" }, h("span", {}, say(r.label)), h("b", {}, f(r, r.you)), h("small", {}, `usually ${f(r, r.usual)}`))),
    rows.length ? null : h("p", { class: "note-line" }, "Nothing stands out here."));
}

function heroCard(meta, e, own, clash = false) {
  const say = voice(own), whom = own ? "you" : "them";
  const plus = e.helps.map((t) => h("li", {}, say(t))), minus = e.hurts.map((t) => h("li", { class: "minus" }, say(t)));
  return h("article", { class: `ov-panel fit-card${clash ? " clash" : ""}` },
    h("header", {}, heroIcon(meta, e.hero_id),
      h("div", {}, h("h3", {}, h("a", { href: `#/heroes/${e.hero_id}` }, heroName(meta, e.hero_id))),
        h("p", {}, clash ? `A worse match than for ${pc(cap(1 - e.pct))} of players` : `A better match than for ${pc(cap(e.pct))} of players`))),
    h("div", { class: "fit-balance", "aria-hidden": "true" }, h("i", { style: { flexGrow: e.for } }), h("i", { class: "minus", style: { flexGrow: e.against } })),
    h("div", { class: "fit-key" }, h("span", {}, `fits ${whom}`), h("span", {}, `works against ${whom}`)),
    h("ul", {}, clash ? [...minus, ...plus.slice(0, 1)] : [...plus, ...minus.slice(0, 2)]),
    e.steady || clash ? null : h("p", { class: "note-line" }, "Less certain: a few games could change this one."));
}

function ownRow(meta, e, own) {
  const say = voice(own);
  const games = `${e.games} game${e.games === 1 ? "" : "s"}`;
  const tip = [e.results != null ? say(`Your results in ${games}: better than ${pc(cap(e.results))} of players on this hero`) : null,
    e.style != null ? say(`Your style: a better match than for ${pc(cap(e.style))} of players`) : "Style not counted: too few games on other heroes",
    e.older ? "Includes some older games" : null].filter(Boolean).join("\n");
  return h("div", { class: "fit-own-row", "data-tip": tip },
    heroIcon(meta, e.hero_id, { small: true }), h("span", {}, heroName(meta, e.hero_id), h("small", {}, `${games}${e.older ? ", some older" : ""}`)),
    h("span", { class: "fit-track", "aria-hidden": "true" }, h("i", { style: { width: pc(cap(e.pct)) } })), h("b", {}, pc(cap(e.pct))));
}

export function heroFitCard(meta, d, own = true) {
  if (!d?.available || !d.games) return null;
  const head = h("h2", {}, own ? "Heroes that suit you" : "Heroes that suit them");
  if (!d.style) {
    return h("section", { class: "section ov-section" }, head,
      h("p", { class: "lede" }, `Needs at least ${d.min_games} recent games to say anything useful; there ${d.games === 1 ? "is 1" : `are ${d.games}`} so far.`));
  }
  const lean = d.leans_on;
  const panels = [habitPanel("More than most", d.style.more, voice(own)), habitPanel("Less than most", d.style.less, voice(own))];
  const cards = [...d.picks.map((e) => heroCard(meta, e, own)), d.clash ? heroCard(meta, d.clash, own, true) : null].filter(Boolean);
  return h("section", { class: "section ov-section herofit" }, head,
    h("p", { class: "lede" }, `Habits from the last ${d.games} games, next to what's usual on the same heroes in those matches. It's about style, not a promise of wins.`,
      lean ? ` ${lean.games} of them were on ${heroName(meta, lean.hero_id)}, so it leans on that hero.` : ""),
    h("div", { class: "fit-style" }, panels),
    cards.length ? h("div", { class: "fit-grid" }, cards) : h("p", { class: "note-line" }, "No hero stands out as a clear match yet."),
    d.own.length ? h("section", { class: "ov-panel fit-own" }, h("h3", {}, own ? "The heroes you already play" : "The heroes they already play"),
      d.own.map((e) => ownRow(meta, e, own)),
      h("p", { class: "note-line" }, "Mostly results on the hero, compared with other players on it; the line is the middle. Style counts more when there are few games.")) : null,
    h("p", { class: "note-line" }, "A good match can still be hard to learn. For players with several heroes, the clearly better match was the one they played better about 6 times in 10."));
}
