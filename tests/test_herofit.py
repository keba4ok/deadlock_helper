"""Heroes that suit you: which games count, own results against style, and the wording of reasons."""

import numpy as np
import polars as pl
import pytest

from deadlock_helper import herofit as hf


def rows_for(players, games=12, heroes=(1, 2, 3, 4), seed=0, noise=0.5):
    """Benchmark rows: players with a stable `fights_joined` habit; it pays off on hero 1 and costs on hero 2."""
    rng = np.random.default_rng(seed)
    out = []
    for a in range(1, players + 1):
        habit = rng.normal()
        for h in heroes:
            for g in range(games):
                row = {n: rng.normal() for n in hf.NAMES}
                row["fights_joined"] = habit + rng.normal(0, .3)
                gain = {1: 1.0, 2: -1.0}.get(h, 0.0) * habit
                out.append({**row, "match_id": len(out), "player_slot": 1, "account_id": a, "hero_id": h, "rank": 90, "score": gain + rng.normal(0, noise)})
    return pl.DataFrame(out)


@pytest.fixture(scope="module")
def model():
    return hf.fit(rows_for(150))


def mine(habit, plan, account=7, score=0.0):
    """(rows, games newest first) for one account; `plan` = [(hero, n)], newest first. Each match has a typical other player."""
    rng = np.random.default_rng(5)
    rows, games = [], []
    m = 10_000
    for h, n in plan:
        for _ in range(n):
            m -= 1
            games.append((m, h))
            base = {"match_id": m, "rank": None}
            rows.append({**base, **{k: rng.normal(0, .3) for k in hf.NAMES}, "fights_joined": habit, "player_slot": 1, "account_id": account, "hero_id": h, "score": score})
            rows.append({**base, **{k: 0.0 for k in hf.NAMES}, "player_slot": 2, "account_id": 99, "hero_id": 3, "score": 0.0})
    return pl.DataFrame(rows, infer_schema_length=None), games


def test_model_finds_the_habit_that_matters(model):
    i, w = hf.NAMES.index("fights_joined"), np.array(model["weights"])
    one, two = model["hero_ids"].index(1), model["hero_ids"].index(2)
    assert w[one, i] > 0 > w[two, i]
    assert np.argmax(np.abs(w[one])) == i


def test_doing_it_or_not_moves_the_match(model):
    pct = {}
    for habit in (1.5, -1.5):
        rows, games = mine(habit, [(3, 20)])
        v = hf.player_view(model, rows, 7, games)
        pct[habit] = {e["hero_id"]: e["pct"] for e in [*v["picks"], *([v["clash"]] if v["clash"] else [])]}
    assert pct[1.5][1] > .75 and pct[1.5][2] < .25   # fits hero 1, works against hero 2
    assert pct[-1.5][2] > .75 and pct[-1.5][1] < .25  # not doing it turns it round


def test_only_recent_games_shape_the_style(model):
    new, g_new = mine(1.5, [(3, 30)])
    old, g_old = mine(-1.5, [(3, 40)])
    old = old.with_columns(pl.col("match_id") - 5000)
    games = g_new + [(m - 5000, h) for m, h in g_old]
    with_old = hf.player_view(model, pl.concat([new, old], how="vertical_relaxed"), 7, games)
    assert with_old["picks"] == hf.player_view(model, new, 7, g_new)["picks"] and with_old["games"] == 30


def test_reaches_back_only_when_needed():
    games = [(100 - i, 1 if i < 25 else 2) for i in range(80)]  # 25 on hero 1, then hero 2
    assert len(hf.others_needed(games, 1)) == hf.ENOUGH and min(hf.others_needed(games, 1)) > 100 - hf.REACH
    assert hf.own_needed(games, 1) == [m for m, h in games[:25]]  # enough recent ones: nothing older
    assert len(hf.own_needed(games, 2)) == hf.OWN_ENOUGH
    assert hf.others_needed([(9, 1), (8, 1)], 1) == []


def test_one_hero_player_is_judged_on_results(model):
    for score, good in ((2.0, True), (-2.0, False)):
        rows, games = mine(-1.5, [(1, 40)], score=score)  # the style clashes with hero 1
        v = hf.player_view(model, rows, 7, games)
        (e,) = v["own"]
        assert e["style"] is None and e["pct"] == e["results"] and (e["pct"] > .9) == good
        assert v["leans_on"] == {"hero_id": 1, "games": 30}
        assert 1 not in [p["hero_id"] for p in v["picks"]]  # a hero they play isn't suggested to them


def test_results_outweigh_style_on_a_hero_you_play(model):
    rows, games = mine(-1.5, [(1, 10), (3, 25)], score=2.0)
    e = next(e for e in hf.player_view(model, rows, 7, games)["own"] if e["hero_id"] == 1)
    assert e["style"] < .25 < .75 < e["pct"] < e["results"]


def test_too_few_games_gives_no_verdict(model):
    rows, games = mine(1.5, [(3, hf.MIN_GAMES - 1)])
    v = hf.player_view(model, rows, 7, games)
    assert v["style"] is None and not v["picks"] and not v["own"] and v["games"] == hf.MIN_GAMES - 1
    assert hf.player_view(model, pl.DataFrame(), 7, games)["games"] == 0
    assert hf.fit(rows_for(3)) is None


def test_habits_read_from_a_real_match(tables):
    q = {}
    rows = hf.habit_rows(lambda t: tables[t].lazy() if t in tables else None, None, q)
    assert rows.height == tables["players"].filter(pl.col("abandon_match_time_s").is_null()).height
    assert set(hf.NAMES) <= set(rows.columns) and "score" in rows.columns
    for n in ("fights_joined", "grouped", "finishing", "melee_dmg", "teamfight_time"):
        assert rows[n].drop_nulls().is_between(0, 1).all(), n
    assert hf.habit_rows(lambda t: None, None, q).is_empty()


def test_a_bad_habit_that_helps_is_worded_as_costing_less(model):
    m = {**model, "weights": [[1.0 if n == "lane_deaths" else 0.0 for n in hf.NAMES]] * len(model["hero_ids"]), "average": [0.0] * len(hf.NAMES)}
    pct = np.full(len(hf.NAMES), .9)
    assert hf._reasons(m, 0, np.ones(len(hf.NAMES)), pct)["helps"] == ["Dying in lane costs less here"]


def test_every_nameable_habit_can_be_listed(model):
    for name, text in hf.HABITS.items():
        rows, games = mine(0.0, [(3, 20)])
        rows = rows.with_columns(pl.when(pl.col("account_id") == 7).then(3.0).otherwise(pl.col(name)).alias(name))
        listed = [x["key"] for x in hf.player_view(model, rows, 7, games)["style"]["more"]]
        assert (name in listed) == (text is not None), name
