"""Train and evaluate all 8 models:  python train.py"""
import pandas as pd
from src import data, evaluate, pipeline
from src.classifiers import ALL as CLASSIFIERS
from src.regression import ALL as REGRESSORS
from src.config import CAT, NUM_CLS, NUM_REG, RESULTS

def main():
    RESULTS.mkdir(exist_ok=True)
    if not data.CHASE.exists() or not data.INNINGS1.exists(): data.build()

    tr, te = data.split(data.load_chase()); feat = NUM_CLS + CAT
    print(f"CLASSIFICATION train={tr[feat].shape} test={te[feat].shape}")
    fitted, rows = {}, []
    for m in CLASSIFIERS:
        gs, secs = pipeline.train(m, NUM_CLS, "clf", tr[feat], tr.chase_win, tr.match_id, "f1")
        fitted[m.NAME] = gs
        rows.append(evaluate.cls_row(m, gs, tr[feat], tr.chase_win, te[feat], te.chase_win, secs))
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "cls_results.csv", index=False)
    evaluate.cls_summary(R, fitted, te[feat], te.chase_win)
    print(R.drop(columns="Best_Params").round(4).to_string(index=False))

    tr, te = data.split(data.load_innings1(), drop_dl=True); feat = NUM_REG + CAT
    print(f"\nREGRESSION train={tr[feat].shape} test={te[feat].shape}")
    rows = []
    for m in REGRESSORS:
        gs, secs = pipeline.train(m, NUM_REG, "reg", tr[feat], tr.final_total, tr.match_id, "neg_mean_squared_error")
        rows.append(evaluate.reg_row(m, gs, tr[feat], tr.final_total, te[feat], te.final_total, secs))
    RR = pd.DataFrame(rows); RR.to_csv(RESULTS / "reg_results.csv", index=False)
    print(RR.drop(columns="Best_Params").round(3).to_string(index=False))

if __name__ == "__main__":
    main()
