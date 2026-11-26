"""Raw JSON -> snapshot CSVs, loading, and the season split."""
import glob, json, zipfile
import pandas as pd
from pathlib import Path
from .config import DATA, TEST_SEASON

CHASE, INNINGS1 = DATA / "chase.csv", DATA / "innings1.csv"

def _legal(d):
    ex = d.get("extras", {})
    return 0 if ("wides" in ex or "noballs" in ex) else 1

def _snapshots(path):
    d = json.load(open(path)); i = d["info"]; o = i.get("outcome", {})
    if "winner" not in o or len(d["innings"]) < 2: return None
    if any(x.get("super_over") for x in d["innings"]): return None
    inn1, inn2 = d["innings"][:2]
    tgt = inn2.get("target", {}); limit = tgt.get("overs", 20)
    base = dict(match_id=Path(path).stem, season_label=str(i["season"]), date=i["dates"][0],
                venue=i["venue"], toss_winner=i["toss"]["winner"], toss_decision=i["toss"]["decision"],
                dl_method=int(limit != 20 or "method" in o))
    total1 = sum(x["runs"]["total"] for ov in inn1["overs"] for x in ov["deliveries"])
    cls, reg = [], []
    score = wk = balls = 0
    for ov in inn2["overs"]:
        for x in ov["deliveries"]:
            score += x["runs"]["total"]; wk += len(x.get("wickets", [])); balls += _legal(x)
        done = balls // 6
        if balls % 6 or done >= limit or wk >= 10 or score >= tgt["runs"]: break
        rem = limit * 6 - balls
        cls.append(dict(base, innings=2, target=tgt["runs"], current_score=score, wickets_lost=wk,
            overs_completed=done, balls_remaining=rem, current_run_rate=round(score / done, 3),
            required_run_rate=round((tgt["runs"] - score) * 6 / rem, 3),
            batting_team=inn2["team"], bowling_team=inn1["team"], chase_win=int(o["winner"] == inn2["team"])))
    score = wk = balls = 0
    for ov in inn1["overs"]:
        for x in ov["deliveries"]:
            score += x["runs"]["total"]; wk += len(x.get("wickets", [])); balls += _legal(x)
        done = balls // 6
        if balls % 6 or done > 10: break
        reg.append(dict(base, innings=1, current_score=score, wickets_lost=wk, overs_completed=done,
            balls_remaining=120 - balls, current_run_rate=round(score / done, 3),
            batting_team=inn1["team"], bowling_team=inn2["team"], final_total=total1))
    return cls, reg

def build():
    """Rebuild chase.csv and innings1.csv from data/raw/psl_json.zip."""
    raw = DATA / "raw"
    if not (raw / "psl_json").exists():
        zipfile.ZipFile(raw / "psl_json.zip").extractall(raw / "psl_json")
    C, R = [], []
    for f in sorted(glob.glob(str(raw / "psl_json" / "*.json"))):
        s = _snapshots(f)
        if s: C += s[0]; R += s[1]
    c, r = pd.DataFrame(C), pd.DataFrame(R)
    order = c.groupby("season_label").date.min().sort_values().index.tolist()
    for df in (c, r): df["season"] = df.season_label.map({s: n + 1 for n, s in enumerate(order)})
    c.to_csv(CHASE, index=False); r.to_csv(INNINGS1, index=False)

def load_chase():
    return pd.read_csv(CHASE)

def load_innings1():
    return pd.read_csv(INNINGS1)

def split(df, drop_dl=False):
    """Train = seasons before TEST_SEASON, test = TEST_SEASON."""
    if drop_dl: df = df[df.dl_method == 0]
    return df[df.season < TEST_SEASON], df[df.season == TEST_SEASON]
