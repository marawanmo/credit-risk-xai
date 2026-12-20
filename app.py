import streamlit as st, pandas as pd, numpy as np, joblib, json, datetime, os, itertools
import shap, matplotlib.pyplot as plt

st.set_page_config(page_title="Credit-Risk Decision Support", layout="wide")
model = joblib.load("models/final_pipeline_rf.joblib")
meta = json.load(open("models/model_meta.json"))
THR, VER = meta["threshold"], meta["version"]
COLS = meta["num_cols"] + meta["cat_cols"]

st.title("Credit-Risk Decision Support")
st.warning("⚠️ This output SUPPORTS but does NOT REPLACE human decision-making. "
           "Explanations approximate model behaviour; they are not proof of causality.")

CAT = {
 "checking_status": ["A11","A12","A13","A14"],
 "credit_history": ["A30","A31","A32","A33","A34"],
 "purpose": ["A40","A41","A42","A43","A44","A45","A46","A48","A49","A410"],
 "savings": ["A61","A62","A63","A64","A65"],
 "employment_since": ["A71","A72","A73","A74","A75"],
 "personal_status_sex": ["A91","A92","A93","A94"],
 "other_debtors": ["A101","A102","A103"],
 "property": ["A121","A122","A123","A124"],
 "other_installment_plans": ["A141","A142","A143"],
 "housing": ["A151","A152","A153"],
 "job": ["A171","A172","A173","A174"],
 "telephone": ["A191","A192"],
 "foreign_worker": ["A201","A202"]}
NUM = {"duration_months":(4,72,12), "credit_amount":(250,20000,2000),
       "installment_rate":(1,4,3), "residence_since":(1,4,2), "age":(18,80,35),
       "existing_credits":(1,4,1), "num_dependents":(1,2,1)}

with st.sidebar:
    st.header("Applicant")
    row = {}
    for k,(lo,hi,d) in NUM.items():
        row[k] = st.number_input(k, lo, hi, d)
    for k,v in CAT.items():
        row[k] = st.selectbox(k, v)

def validate(r):
    errs = []
    for k,(lo,hi,_) in NUM.items():
        if r.get(k) is None or not (lo <= r[k] <= hi): errs.append(f"{k} out of range [{lo},{hi}]")
    for k,v in CAT.items():
        if r.get(k) not in v: errs.append(f"{k} invalid")
    return errs

def log(prob, pred):
    os.makedirs("logs", exist_ok=True)
    pd.DataFrame([{"timestamp": datetime.datetime.now().isoformat(), "model_version": VER,
                   "probability": round(prob,4), "decision": pred}]) \
      .to_csv("logs/audit_log.csv", mode="a", header=not os.path.exists("logs/audit_log.csv"), index=False)

def counterfactual(r):
    feats = {"duration_months":[6,9,12,15,18,24,30,36,48], "credit_amount":None,
             "checking_status":["A11","A12","A13","A14"], "savings":["A61","A62","A63","A64","A65"],
             "employment_since":["A71","A72","A73","A74","A75"]}
    rank = {k: CAT[k] for k in ["checking_status","savings","employment_since"]}
    best = None
    for k in (1,2):
        for combo in itertools.combinations(feats, k):
            opts = []
            for f in combo:
                if f == "credit_amount": opts.append([(f,int(r[f]*m)) for m in (0.4,0.5,0.7,0.85)])
                elif f == "duration_months": opts.append([(f,v) for v in feats[f] if v < r[f]])
                else: opts.append([(f,v) for v in feats[f] if rank[f].index(v) > rank[f].index(r[f])])
            for ch in itertools.product(*opts):
                r2 = dict(r); r2.update(dict(ch))
                p2 = model.predict_proba(pd.DataFrame([r2])[COLS])[0,1]
                if p2 < THR:
                    cost = sum(1 if f not in NUM else abs(v-r[f])/max(r[f],1) for f,v in ch)
                    if best is None or cost < best[0]: best = (cost, ch, p2)
        if best: return best
    return None

if st.button("Predict"):
    errs = validate(row)
    if errs:
        st.error("Invalid input: " + "; ".join(errs)); st.stop()
    X = pd.DataFrame([row])[COLS]
    prob = float(model.predict_proba(X)[0,1])
    pred = "HIGH RISK (review/reject)" if prob >= THR else "LOW RISK"
    log(prob, pred)

    c1, c2 = st.columns(2)
    c1.metric("Predicted category", pred)
    c2.metric("P(bad credit)", f"{prob:.1%}", help=f"Decision threshold = {THR}")
    if abs(prob - THR) < 0.10:
        st.warning("Low confidence: probability is close to the decision threshold. Human review required.")
    st.caption(f"Model {VER} | {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")

    prep, rf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(X); Xt = Xt.toarray() if hasattr(Xt,"toarray") else Xt
    names = prep.get_feature_names_out()
    ex = shap.TreeExplainer(rf)
    sv = ex.shap_values(Xt)
    sv = sv[1][0] if isinstance(sv, list) else (sv[0,:,1] if sv.ndim==3 else sv[0])
    s = pd.Series(sv, index=names)

    a, b = st.columns(2)
    a.subheader("Factors INCREASING risk"); a.write(s[s>0].sort_values(ascending=False).head(5).round(3))
    b.subheader("Factors DECREASING risk"); b.write(s[s<0].sort_values().head(5).round(3))

    top = s.reindex(s.abs().sort_values(ascending=False).head(10).index).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7,4))
    ax.barh(top.index, top.values, color=["crimson" if v>0 else "steelblue" for v in top.values])
    ax.set_title("Local explanation (SHAP)"); st.pyplot(fig)

    st.subheader("Counterfactual")
    if prob < THR:
        st.info("Already below the risk threshold.")
    else:
        cf = counterfactual(row)
        if cf: st.success("Smallest feasible change: " + ", ".join(f"{f} -> {v}" for f,v in cf[1]) +
                          f" (new P = {cf[2]:.1%}). Age/sex are never suggested.")
        else: st.info("No feasible counterfactual found within 2 changes.")
