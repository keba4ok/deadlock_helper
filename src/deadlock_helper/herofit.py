"""Heroes that suit how you play.

A player's habits (team fights joined, lane swaps, headshots, objective damage, ...) carry over from hero to
hero once each is measured against what is usual on the hero played. The benchmark's players with several
heroes show which habits go with doing better on one hero than on another, and with sticking to it. Both are
ridge regressions; a hero's match is their sum over the player's habits, so a habit you lack lowers it.

Checked on players kept out of the fit: of two heroes a player has 5+ games on, the better match was the
better-graded one about 54% of the time, and 57-60% for the clearest fifth of pairs, also on later games and on
heroes new to the player (50% is chance). Win rates barely differ, so this is about style, not a promise of
wins. Few low-rank players were in that check.

On a hero you already play, your own results say more than your style: on later games the hero with the better
earlier results was the better one 60% of the time, 72-75% for the clearest fifth. So there the verdict is
mostly your results, with style filling in while you have few games (RESULTS_K was the best of 1-12, with 1).

Your habits are compared with the other players of your own matches: habits differ by rank, and the benchmark
is mostly high-level games. Only recent games count, since the first games on an account say little about how
someone plays now.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import grades
from .features import with_lane_souls_10

FORMAT = 1          # bump when the fit changes: cached models from an older one are dropped
WINDOW = 30         # your newest games the profile is built from
ENOUGH = 20         # for a hero you play, style is read from at least this many of your games on other heroes...
OWN_ENOUGH = 10     # ...and results from at least this many on the hero itself...
REACH = 60          # ...reaching back up to this many games for them
RESULTS_K = 2       # results count n / (n + this) after n games on the hero, style the rest
LEANS = 0.6         # one hero in this share of the games: the profile leans on it, and the card says so
MIN_GAMES = 15      # fewer than this and there is no verdict
SHRINK = 10         # habits are pulled towards average by this many games' worth
MIN_HERO_GAMES = 5  # games on a hero before it counts, for the benchmark's players and for yours
STEADY = 0.75       # a pick is steady when it stays among the TOP best matches in this share of resamples
TOP = 8
PICKS = 5
STYLE_LINES = 5     # habits listed on each side, the furthest from usual first
GOOD_MATCH = 0.75
STANDS_OUT = 0.15   # a habit is named when its percentile is at least this far from the middle
KEYS = ["match_id", "player_slot"]
_PAIR_RIDGE, _PLAYS_RIDGE = 1000.0, 200.0

# habit: (what it is, text when you do it more than most, text when less, text when doing less of it helps or
# costs little, text when doing more of it works against you). None: it counts, but isn't shown as a reason.
HABITS: dict[str, tuple[str, str, str, str | None, str | None] | None] = {
    "headshots": ("Headshot rate", "You land a lot of headshots", "You land few headshots", "Few headshots cost less here", "Your headshots count for less here"),
    "aim": ("Shots that hit heroes", "You're accurate", "Your accuracy is low", "Lower accuracy costs less here", "Your accuracy counts for less here"),
    "close_range": ("Hits from up close", "You fight up close", "You rarely fight up close", None, None),
    "long_range": ("Hits from far away", "You shoot from far away", "You rarely shoot from far away", None, None),
    "gun_volume": ("Bullets landed on heroes per min", "You land a lot of bullets", "You land few bullets", "Landing few bullets costs less here", "Landing many bullets counts for less here"),
    "melee_dmg": ("Melee, share of your damage", "You use melee a lot", "You deal little melee damage", None, None),
    "parries": ("Parries per 10 min", "You parry a lot", "You rarely parry", "Rarely parrying costs less here", "Your parries count for less here"),
    "parry_whiffs": ("Missed parries per 10 min", "You miss a lot of parries", "You rarely miss a parry", None, None),
    "denies": ("Denies by 10:00", "You deny a lot in lane", "You rarely deny in lane", "Few denies cost less here", "Your denies count for less here"),
    "lane_farm": ("Trooper souls by 10:00", "You farm well in lane", "Your lane farm is low", "Low lane farm costs less here", "Your lane farm counts for less here"),
    "lane_damage": ("Hero damage in lane", "You deal a lot of damage in lane", "Your lane damage is low", "Low lane damage costs less here", "Your lane damage counts for less here"),
    "lane_dmg_taken": ("Damage taken in lane", "You take a lot of damage in lane", "You take little damage in lane", None, None),
    "lane_push": ("Objective damage in lane", "You hit objectives early", "You rarely hit objectives early", "Few early objective hits cost less here", "Hitting objectives early counts for less here"),
    "lane_deaths": ("Deaths by 10:00", "You die often in lane", "You rarely die in lane", None, None),
    "lane_base": ("Time in base by 10:00", "You go back to base often in lane", "You rarely go back to base in lane", None, None),
    "leave_lane": ("When you first leave lane", "You stay in lane long", "You leave lane early", None, None),
    "early_jungle": ("Time in the jungle by 10:00", "You jungle early", "You rarely jungle early", None, None),
    "mid_jungle": ("Time in the jungle, 10–20 min", "You jungle a lot mid game", "You rarely jungle mid game", None, None),
    "roam": ("Time in other lanes, 10–20 min", "You move between lanes a lot", "You rarely switch lanes", None, None),
    "enemy_side": ("Time on the enemy side, 10–20 min", "You play on the enemy side a lot", "You rarely cross to the enemy side", None, None),
    "crates": None,
    "deaths": ("Deaths per 10 min", "You die often", "You rarely die", None, None),
    "die_first": ("Team fights you die first in", "You often die first in team fights", "You rarely die first in team fights", None, None),
    "fights_joined": ("Team fights you join", "You join most team fights", "You skip many team fights", None, None),
    "kill_part": ("Kills you took part in", "You're part of most kills", "You're part of few kills", "Taking part in few kills costs less here", None),
    "finishing": ("Kills, out of your kills and assists", "You finish kills yourself", "You get more assists than most", None, None),
    "grouped": ("Time close to teammates", "You stay close to teammates", "You often play alone", None, None),
    "skirmish": ("Time in small fights", "You take a lot of small fights", "You take few small fights", None, None),
    "teamfight_time": ("Time in team fights", "You spend a lot of time in team fights", "You spend little time in team fights", None, None),
    "moving": None,
    "dmg_taken": ("Damage taken per min", "You take a lot of damage", "You take little damage", None, None),
    "objectives": ("Damage to objectives per min", "You hit objectives a lot", "You rarely hit objectives", "Low objective damage costs less here", "Your objective damage counts for less here"),
    "midboss": None,
    "unspent": None,
}
NAMES = list(HABITS)
# a bad habit that works out on a hero, or a good one that doesn't: said as what it costs or is worth there
FORGIVEN = {"lane_deaths": "Dying in lane costs less here", "lane_dmg_taken": "Taking damage in lane costs less here",
            "deaths": "Dying often costs less here", "die_first": "Dying first in team fights costs less here",
            "dmg_taken": "Taking a lot of damage costs less here", "parry_whiffs": "Missed parries cost less here"}
WASTED = {"lane_deaths": "Rarely dying in lane counts for less here", "lane_dmg_taken": "Avoiding damage in lane counts for less here",
          "deaths": "Rarely dying counts for less here", "die_first": "Not dying first counts for less here",
          "dmg_taken": "Avoiding damage counts for less here", "parry_whiffs": "Clean parrying counts for less here"}
LOW_TIER = 5        # rank tiers up to this one: heroes do slightly better or worse there than in the whole benchmark
PERCENT = {"headshots", "aim", "close_range", "long_range", "melee_dmg", "lane_base", "early_jungle", "mid_jungle", "roam", "enemy_side",
           "die_first", "fights_joined", "kill_part", "finishing", "grouped", "skirmish", "teamfight_time"}
UNITS = {**dict.fromkeys(PERCENT, "share"), "leave_lane": "time"}  # the rest are counts

Scan = Callable[[str], pl.LazyFrame | None]


# ------------------------------------------------------------------ habits
def habit_rows(scan: Scan, match_ids: list[int] | None, quantiles: dict[str, Any]) -> pl.DataFrame:
    """One row per player and game with every habit in NAMES and the game's `score` (grades.py, against the
    benchmark `quantiles`). Players who left are dropped."""
    def table(name: str) -> pl.LazyFrame | None:
        lf = scan(name)
        return lf.filter(pl.col("match_id").is_in(match_ids)) if lf is not None and match_ids is not None else lf

    need = {t: table(t) for t in ("players", "player_features", "stats", "damage", "activity_minutes", "player_extra", "bullet_range")}
    if any(lf is None for lf in need.values()):
        return pl.DataFrame()
    c = pl.col
    players = need["players"].filter(c("abandon_match_time_s").is_null()).select(
        *KEYS, "account_id", "hero_id", "team", "won", "kills", "deaths", "assists", "rank", "abandon_match_time_s")
    feats = with_lane_souls_10(need["player_features"])
    drop = [x for x in ("hero_id", "team", "won", "kills", "deaths", "assists") if x in feats.collect_schema().names()]
    extra = need["player_extra"].select(*KEYS, "parry_success", "parry_miss", "unspent_per_min", "powerups_permanent")
    bullets = need["bullet_range"].select(*KEYS, "hero_accuracy", "bullet_close_share", "bullet_far_share")
    end = need["stats"].sort("time_s").group_by(KEYS).last().select(
        *KEYS, "boss_damage", "teammate_healing", "teammate_barriering", "player_damage_taken")
    lane = need["stats"].filter(c("time_s") == 540).unique(KEYS).select(
        *KEYS, lane_d=c("player_damage"), lane_t=c("player_damage_taken"), lane_b=c("boss_damage"))
    dealt = (need["damage"].filter((c("stat") == "damage") & c("target_slot").is_between(1, 12))
             .group_by("match_id", player_slot=c("dealer_slot"))
             .agg(melee=c("value").filter(c("source_kind") == "melee").sum(), dealt=c("value").sum()))
    acts = [x for x in need["activity_minutes"].collect_schema().names() if x.startswith("a_")]
    active = need["activity_minutes"].group_by(KEYS).agg(
        t_moving=c("a_moving").sum(), t_skirmish=c("a_skirmish").sum(), t_fight=c("a_teamfight").sum(),
        t_grouped=c("grouped").sum(), t_alive=pl.sum_horizontal(*[c(a).cast(pl.Int64) for a in acts if a != "a_dead"]).sum())
    rows = players.join(feats.drop(drop), on=KEYS)
    for t in (extra, bullets, end, lane, dealt, active):
        rows = rows.join(t, on=KEYS, how="left")
    rows = grades.derive(rows.collect())
    if rows.is_empty():
        return rows
    # scored before the habits are named: some share a name with a column the score reads (deaths)
    rows = rows.join(grades.score_rows(rows, quantiles).select(*KEYS, "score"), on=KEYS)
    mins = c("duration_s").cast(pl.Float64) / 60
    share = lambda a, b: pl.when(b > 0).then(a.cast(pl.Float64) / b)  # noqa: E731
    return rows.with_columns(
        headshots=c("headshot_rate"), aim=c("hero_accuracy"), close_range=c("bullet_close_share"), long_range=c("bullet_far_share"),
        gun_volume=c("hero_hits_per_min"), melee_dmg=share(c("melee"), c("dealt")),
        parries=c("parry_success") / mins * 10, parry_whiffs=c("parry_miss") / mins * 10,
        denies=c("denies_10"), lane_farm=c("lane_souls_10"), lane_damage=c("lane_d"), lane_dmg_taken=c("lane_t"), lane_push=c("lane_b"),
        lane_deaths=c("deaths_0_10"), lane_base=c("base_0_10"), leave_lane=c("left_lane_s"),
        early_jungle=c("jungle_0_10"), mid_jungle=c("jungle_10_20"), roam=c("other_lane_10_20"), enemy_side=c("enemy_half_10_20"),
        crates=c("income_crates"), deaths=c("deaths_per_10"), die_first=share(c("teamfight_first_deaths"), c("team_fights")),
        fights_joined=c("teamfight_presence"), kill_part=c("kill_participation"), finishing=share(c("kills"), c("kills") + c("assists")),
        grouped=share(c("t_grouped"), c("t_alive")), skirmish=share(c("t_skirmish"), c("t_alive")),
        teamfight_time=share(c("t_fight"), c("t_alive")), moving=share(c("t_moving"), c("t_alive")),
        dmg_taken=c("player_damage_taken") / mins, objectives=c("objective_damage_per_min"), midboss=c("midboss_presence"),
        unspent=c("unspent_minutes"),
    ).with_columns(c(NAMES).cast(pl.Float64).fill_nan(None))


def _standard(rows: pl.DataFrame, heroes: dict[str, dict[str, list[float]]]) -> np.ndarray:
    """Each habit as distance from the hero's median in spreads, capped at 3. NaN without data."""
    out = np.full((rows.height, len(NAMES)), np.nan)
    hero = rows["hero_id"].to_numpy()
    values = rows.select(NAMES).to_numpy().astype(float)
    for h in np.unique(hero):
        q = heroes.get(str(h))
        if q is None:
            continue
        mid, spread = np.array(q["mid"]), np.array(q["spread"])
        m = hero == h
        out[m] = np.clip((values[m] - mid) / np.where(spread > 1e-9, spread, np.nan), -3, 3)
    return out


# ------------------------------------------------------------------ the fit
def fit(rows: pl.DataFrame) -> dict[str, Any] | None:
    """The model from benchmark rows (habit_rows of whole matches), JSON-ready."""
    rows = rows.filter(pl.col("score").is_not_null())
    if rows.is_empty():
        return None
    c = pl.col
    ref = rows.group_by("hero_id").agg(
        *[c(n).quantile(p).alias(f"{n}|{p}") for n in NAMES for p in (.1, .5, .9)], sm=c("score").mean(), ss=c("score").std())
    heroes = {str(r["hero_id"]): {"mid": [r[f"{n}|0.5"] if r[f"{n}|0.5"] is not None else 0.0 for n in NAMES],
                                  "spread": [((r[f"{n}|0.9"] or 0) - (r[f"{n}|0.1"] or 0)) / 2.563 for n in NAMES]} for r in ref.iter_rows(named=True)}
    z = _standard(rows, heroes)
    # habits differ by rank: take out what is usual for the match's rank tier
    tier = rows.select((c("rank").mean().over("match_id") // 10).clip(2, 10).fill_null(0)).to_series().to_numpy()
    for t in np.unique(tier):
        if t:
            m = tier == t
            z[m] -= np.nan_to_num(np.array([np.nanmean(col) if (~np.isnan(col)).any() else 0 for col in z[m].T]))
    k = len(NAMES)
    low = dict(rows.filter(pl.Series((tier > 0) & (tier <= LOW_TIER))).join(ref.select("hero_id", "sm"), on="hero_id")
               .group_by("hero_id").agg((c("score") - c("sm")).sum() / (pl.len() + 200)).rows())
    base = rows.select("account_id", "hero_id", "score").join(ref.select("hero_id", "sm", "ss"), on="hero_id", how="left", maintain_order="left")
    per = (pl.concat([base.select("account_id", "hero_id", perf=(c("score") - c("sm")) / c("ss")),
                      pl.DataFrame(z, schema=NAMES, orient="row").with_columns(c(NAMES).fill_nan(None))], how="horizontal")
           .filter(c("account_id").is_not_null() & (c("account_id") > 0))
           .group_by("account_id", "hero_id").agg(n=pl.len(), perf=c("perf").mean(), *[c(x).mean() for x in NAMES])
           .filter(c("n") >= 3).filter(((c("n") >= MIN_HERO_GAMES).sum().over("account_id")) >= 2).sort("account_id", "hero_id"))
    if per.height < 50:
        return None
    accounts, hero_ids = per["account_id"].unique().sort().to_list(), per["hero_id"].unique().sort().to_list()
    ai, hi = {a: i for i, a in enumerate(accounts)}, {h: i for i, h in enumerate(hero_ids)}
    nh = len(hero_ids)
    games, perf, habit = np.zeros((len(accounts), nh)), np.zeros((len(accounts), nh)), np.zeros((len(accounts), nh, k))
    x = np.nan_to_num(per.select(NAMES).to_numpy().astype(float))
    for a, h, n, p, v in zip(per["account_id"], per["hero_id"], per["n"], per["perf"], x):
        games[ai[a], hi[h]], perf[ai[a], hi[h]], habit[ai[a], hi[h]] = n, p or 0.0, v * n
    total, summed = games.sum(1), habit.sum(1)
    scale = (summed / total[:, None]).std(0)
    scale = np.where(scale > 1e-9, scale, 1.0)

    def profile(i: int, without: list[int]) -> np.ndarray:
        n = total[i] - games[i, without].sum()
        return (summed[i] - habit[i, without].sum(0)) / (n + SHRINK) / scale

    # 1) of two heroes someone plays, which goes better given their habits on the others
    size = nh * k + nh
    xx, xy = np.zeros((size, size)), np.zeros(size)
    pairs = []
    for i in range(len(accounts)):
        js = np.flatnonzero(games[i] >= MIN_HERO_GAMES)
        mine = [(a, b) for q, a in enumerate(js) for b in js[q + 1:] if total[i] - games[i, a] - games[i, b] >= 10]
        for a, b in mine:
            p = np.append(profile(i, [a, b]), 1.0)
            w = min(1 / (1 / games[i, a] + 1 / games[i, b]), 15) / np.sqrt(len(mine))
            pairs.append((a, b, w, p, perf[i, a] - perf[i, b]))
    if len(pairs) < 50:
        return None
    index = [np.append(np.arange(k) + h * k, nh * k + h) for h in range(nh)]
    pa, pb = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    pw, px, pd = np.array([p[2] for p in pairs]), np.array([p[3] for p in pairs]), np.array([p[4] for p in pairs])
    for a, b in {(p[0], p[1]) for p in pairs}:
        m = (pa == a) & (pb == b)
        s = (px[m] * pw[m][:, None]).T @ px[m]
        t = (px[m] * pw[m][:, None]).T @ pd[m]
        ia, ib = index[a], index[b]
        xx[np.ix_(ia, ia)] += s
        xx[np.ix_(ib, ib)] += s
        xx[np.ix_(ia, ib)] -= s
        xx[np.ix_(ib, ia)] -= s
        xy[ia] += t
        xy[ib] -= t
    better = np.linalg.solve(xx + np.diag(np.r_[np.full(nh * k, _PAIR_RIDGE), np.ones(nh)]), xy)[:nh * k].reshape(nh, k)
    # 2) which heroes people with these habits keep playing
    plays = np.zeros((nh, k))
    for j in range(nh):
        who = np.flatnonzero(total - games[:, j] >= 10)
        if len(who) < 20:
            continue
        p = np.array([profile(i, [j]) for i in who])
        p -= p.mean(0)
        t = (games[who, j] >= MIN_HERO_GAMES).astype(float)
        plays[j] = np.linalg.solve(p.T @ p + _PLAYS_RIDGE * np.eye(k), p.T @ (t - t.mean())) / max(t.std(), .05)

    def level(w: np.ndarray) -> np.ndarray:  # same say for both parts
        w = w - w.mean(0)
        return w / max((px[:, :k] * (w[pa] - w[pb])).sum(1).std(), 1e-9)

    weights = level(better) + level(plays)
    everyone = np.array([profile(i, []) for i in range(len(accounts)) if total[i] >= 20])
    if len(everyone) < 20:
        return None
    grid = np.linspace(0, 1, 101)
    results = per.filter(c("n") >= MIN_HERO_GAMES)["perf"].drop_nulls().to_numpy()
    for row in ref.iter_rows(named=True):
        heroes[str(row["hero_id"])]["score"] = [row["sm"] or 0.0, row["ss"] or 1.0, low.get(row["hero_id"], 0.0)]
    return {"format": FORMAT, "habits": NAMES, "heroes": heroes, "hero_ids": hero_ids, "scale": scale.tolist(), "weights": weights.tolist(),
            "average": everyone.mean(0).tolist(), "habit_q": np.quantile(everyone, grid, axis=0).T.tolist(),
            "match_q": np.quantile(everyone @ weights.T, grid, axis=0).T.tolist(), "results_q": np.quantile(results, grid).tolist(),
            "players": len(accounts)}


def cached_model(cache_dir: Path, version: str, rows_fn: Callable[[], pl.DataFrame]) -> dict[str, Any] | None:
    f = cache_dir / f"{hashlib.sha256(f'h{FORMAT}|g{grades.GRADE_VERSION}|{version}'.encode()).hexdigest()[:12]}.json"
    if f.exists():
        return json.loads(f.read_text())
    model = fit(rows_fn())
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(model))
    return model


# ------------------------------------------------------------------ one player
def own_needed(games: list[tuple[int, int]], hero_id: int) -> list[int]:
    """Match ids for your results on a hero: the newest WINDOW games, reaching back until there are OWN_ENOUGH."""
    recent = [m for m, h in games[:WINDOW] if h == hero_id]
    older = [m for m, h in games[WINDOW:REACH] if h == hero_id]
    return recent + older[:max(0, OWN_ENOUGH - len(recent))]


def others_needed(games: list[tuple[int, int]], hero_id: int) -> list[int]:
    """Match ids to read your style from for a hero you play: your games on other heroes among the newest WINDOW, reaching
    back up to REACH games until there are ENOUGH. `games` = (match_id, hero_id), newest first."""
    recent = [m for m, h in games[:WINDOW] if h != hero_id]
    older = [m for m, h in games[WINDOW:REACH] if h != hero_id]
    return recent + older[:max(0, ENOUGH - len(recent))]


def main_heroes(games: list[tuple[int, int]]) -> list[int]:
    """Heroes with MIN_HERO_GAMES+ games in the newest REACH, most played first."""
    counts: dict[int, int] = {}
    for _, h in games[:REACH]:
        counts[h] = counts.get(h, 0) + 1
    return sorted((h for h, n in counts.items() if n >= MIN_HERO_GAMES), key=lambda h: -counts[h])


def _percentile(q: list[float], v: float) -> float:
    return float(np.interp(v, q, np.linspace(0, 1, len(q)))) if q[-1] > q[0] else 0.5


def _reasons(model: dict[str, Any], hero: int, habits: np.ndarray, pct: np.ndarray) -> dict[str, Any]:
    """What adds to and takes from a hero's match. Only habits that stand out are named."""
    part = np.array(model["weights"][hero]) * (habits - np.array(model["average"]))
    helps, hurts = [], []
    for i in np.argsort(-np.abs(part)):
        text = HABITS[NAMES[i]]
        if text is None or abs(pct[i] - .5) < STANDS_OUT:
            continue
        _, more, less, less_ok, more_wasted = text
        high = pct[i] > .5
        if part[i] > 0:
            helps.append(FORGIVEN.get(NAMES[i], more) if high else less_ok or less)
        else:
            hurts.append((more_wasted or more) if high else WASTED.get(NAMES[i], less))
    return {"for": float(part[part > 0].sum()), "against": float(-part[part < 0].sum()), "helps": helps[:3], "hurts": hurts[:3]}


def player_view(model: dict[str, Any], rows: pl.DataFrame, account_id: int, games: list[tuple[int, int]],
                tier: int | None = None) -> dict[str, Any]:
    """The card: how the account plays, the heroes that suit it, one that doesn't, and the ones it plays.
    `rows` = habit_rows of its matches (all 12 players); `games` = its (match_id, hero_id), newest
    first; `tier` = its estimated rank tier."""
    out: dict[str, Any] = {"games": 0, "min_games": MIN_GAMES, "style": None, "picks": [], "clash": None, "own": [], "leans_on": None}
    if rows.is_empty():
        return out
    z = _standard(rows, model["heroes"])
    match, mine = rows["match_id"].to_numpy(), (rows["account_id"].fill_null(0) == account_id).to_numpy()
    values = rows.select(NAMES).to_numpy().astype(float)
    hero_col = rows["hero_id"].to_numpy()
    scale, weights = np.array(model["scale"]), np.array(model["weights"])
    have = set(match[mine].tolist())
    games = [g for g in games if g[0] in have]

    def habits(ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(your games' habits against the other players of the same matches, those players' average, your rows)"""
        inside = np.isin(match, ids)
        others = z[inside & ~mine]
        lobby = np.array([np.nanmean(c) if (~np.isnan(c)).any() else 0.0 for c in others.T]) if len(others) else np.zeros(len(NAMES))
        at = np.flatnonzero(inside & mine)
        return np.nan_to_num(z[at] - lobby), lobby, at

    shrunk = lambda v: v.sum(0) / (len(v) + SHRINK) / scale  # noqa: E731
    match_pct = lambda s: np.array([_percentile(q, x) for q, x in zip(model["match_q"], s)])  # noqa: E731

    recent = [m for m, _ in games[:WINDOW]]
    out["games"] = len(recent)
    if len(recent) < MIN_GAMES:
        return out
    v, lobby, at = habits(recent)
    you = shrunk(v)
    pct = np.array([_percentile(q, x) for q, x in zip(model["habit_q"], you)])

    style = {"more": [], "less": []}
    for i in np.argsort(-np.abs(pct - .5)):
        name = NAMES[i]
        if HABITS[name] is None or abs(pct[i] - .5) < STANDS_OUT:
            continue
        got = values[at, i]
        ok = ~np.isnan(got)
        usual = np.array([model["heroes"][str(h)]["mid"][i] + lobby[i] * model["heroes"][str(h)]["spread"][i]
                          if str(h) in model["heroes"] else np.nan for h in hero_col[at]])
        if not ok.any() or np.isnan(usual[ok]).all():
            continue
        a, b = float(got[ok].mean()), float(np.nanmean(usual[ok]))
        side = "more" if pct[i] > .5 else "less"
        if (a > b) == (side == "more") and len(style[side]) < STYLE_LINES:  # never a line whose two numbers say the opposite
            style[side].append({"key": name, "label": HABITS[name][0], "you": a, "usual": max(b, 0.0), "unit": UNITS.get(name, "count")})
    out["style"] = style

    scores = weights @ you
    pcts = match_pct(scores)
    rng = np.random.default_rng(0)
    ranks = np.array([np.argsort(np.argsort(-(weights @ shrunk(v[rng.integers(0, len(v), len(v))])))) for _ in range(200)])
    steady = (ranks < TOP).mean(0)
    main = main_heroes(games)
    ids = model["hero_ids"]
    entry = lambda j: {"hero_id": ids[j], "pct": float(pcts[j]), "steady": bool(steady[j] >= STEADY), **_reasons(model, j, you, pct)}  # noqa: E731
    new = [j for j in np.argsort(-scores) if ids[j] not in main]
    best = [j for j in new if pcts[j] >= GOOD_MATCH][:PICKS]
    out["picks"] = sorted((entry(j) for j in best), key=lambda e: -e["pct"])
    if new and pcts[new[-1]] <= 1 - GOOD_MATCH:
        out["clash"] = entry(new[-1])

    top_hero = max({h for _, h in games[:WINDOW]}, key=lambda h: sum(x == h for _, x in games[:WINDOW]))
    on_top = sum(h == top_hero for _, h in games[:WINDOW])
    out["leans_on"] = {"hero_id": top_hero, "games": on_top} if on_top >= LEANS * len(recent) else None

    score = rows["score"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    for h in main[:6]:
        ref = model["heroes"].get(str(h))
        if ref is None:
            continue
        own, others = own_needed(games, h), others_needed(games, h)
        got = score[np.isin(match, own) & mine]
        mean, spread, low = ref["score"]
        got = (got[~np.isnan(got)] - mean - (low if tier is not None and tier <= LOW_TIER else 0.0)) / spread
        results = _percentile(model["results_q"], float(got.mean())) if len(got) else None
        style_pct = None
        if h in ids and len(others) >= MIN_GAMES:
            j = ids.index(h)
            style_pct = _percentile(model["match_q"][j], float(weights[j] @ shrunk(habits(others)[0])))
        if results is None and style_pct is None:
            continue
        w = 0.0 if results is None else 1.0 if style_pct is None else len(got) / (len(got) + RESULTS_K)
        out["own"].append({"hero_id": h, "games": len(got), "results": results, "style": style_pct,
                           "pct": w * (results or 0) + (1 - w) * (style_pct or 0), "older": bool(set(own) - set(recent))})
    out["own"].sort(key=lambda e: -e["pct"])
    return out
