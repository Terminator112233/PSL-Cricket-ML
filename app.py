"""Streamlit demo:  streamlit run app.py   (run python train.py once first)"""
import pandas as pd, streamlit as st
from src import data, predict
from src.classifiers import ALL as CLS
from src.regression import ALL as REG
from src.config import RESULTS, FIGURES

st.set_page_config(page_title="PSL Match Predictor", page_icon="🏏", layout="wide")
chase = data.load_chase()
teams, venues = sorted(chase.batting_team.unique()), sorted(chase.venue.unique())
cls_name = {m.NAME: m.SLUG for m in CLS}; reg_name = {m.NAME: m.SLUG for m in REG}

st.title("🏏 PSL match predictor")
st.caption("Models trained on PSL seasons 1–11 and tested on 2026. Outputs are model estimates, not calibrated probabilities.")
t1, t2, t3, t4 = st.tabs(["Chase win probability", "First-innings total", "Replay a 2026 match", "Model results"])

def teams_venue(key):
    a, b = st.columns(2)
    bat = a.selectbox("Batting team", teams, 0, key=key + "bat")
    bowl = b.selectbox("Bowling team", teams, 1, key=key + "bowl")
    venue = st.selectbox("Venue", venues, key=key + "ven")
    c, d = st.columns(2)
    tw = c.selectbox("Toss winner", [bat, bowl], key=key + "tw")
    td = d.selectbox("Toss decision", ["bat", "field"], 1, key=key + "td")
    return dict(bat=bat, bowl=bowl, venue=venue, toss_winner=tw, toss_decision=td)

with t1:
    left, right = st.columns(2)
    with left:
        model = st.selectbox("Model", list(cls_name), index=len(cls_name) - 1)
        a, b = st.columns(2)
        target = a.number_input("Target", 60, 264, 180); score = b.number_input("Current score", 0, 263, 92)
        wk = a.slider("Wickets lost", 0, 9, 3); ov = b.slider("Overs completed", 1, 19, 10)
        ctx = teams_venue("c")
    with right:
        if score >= target: st.error("Score must be below the target.")
        elif ctx["bat"] == ctx["bowl"]: st.error("Batting and bowling team must differ.")
        else:
            p = predict.chase_probability(cls_name[model], target=target, score=score, wickets=wk, overs=ov, **ctx)
            rem = 120 - ov * 6
            st.metric(f"{ctx['bat']} win chance (model estimate)", f"{p:.0%}"); st.progress(p)
            st.write(f"Needs **{target - score}** from **{rem}** balls · required rate **{(target - score) * 6 / rem:.2f}** · current rate **{score / ov:.2f}** · wickets in hand **{10 - wk}**")

with t2:
    left, right = st.columns(2)
    with left:
        model = st.selectbox("Model", list(reg_name), key="rm")
        a, b = st.columns(2)
        score = a.number_input("Current score", 0, 200, 78, key="rs"); wk = b.slider("Wickets lost", 0, 9, 2, key="rw")
        ov = st.slider("Overs completed", 1, 10, 10, key="ro"); ctx = teams_venue("r")
    with right:
        if ctx["bat"] == ctx["bowl"]: st.error("Batting and bowling team must differ.")
        else:
            t = predict.predict_total(reg_name[model], score=score, wickets=wk, overs=ov, **ctx)
            st.metric("Projected first-innings total", f"{t:.0f}"); st.caption("Linear Regression MAE on 2026 is about 23 runs.")

with t3:
    test = chase[chase.season == 12]
    mid = st.selectbox("2026 match", sorted(test.match_id.unique()), format_func=lambda m: f"{test[test.match_id == m].date.iloc[0]} · {test[test.match_id == m].batting_team.iloc[0]} chasing")
    model = st.selectbox("Model", list(cls_name), index=len(cls_name) - 1, key="pm")
    snap = test[test.match_id == mid].sort_values("overs_completed")
    st.line_chart(pd.DataFrame({"Chasing team win probability": predict.replay(cls_name[model], snap)}, index=snap.overs_completed))
    st.write(f"Actual result: **{snap.batting_team.iloc[0]} {'won' if snap.chase_win.iloc[0] else 'lost'}** the chase (target {snap.target.iloc[0]}).")

with t4:
    st.subheader("Classifiers (2026 test set)")
    st.dataframe(pd.read_csv(RESULTS / "cls_results.csv").drop(columns="Best_Params").round(3), hide_index=True)
    st.subheader("Regression Models")
    st.dataframe(pd.read_csv(RESULTS / "reg_results.csv").drop(columns="Best_Params").round(3), hide_index=True)
    a, b = st.columns(2); a.image(str(FIGURES / "roc.png")); b.image(str(FIGURES / "importance.png"))
