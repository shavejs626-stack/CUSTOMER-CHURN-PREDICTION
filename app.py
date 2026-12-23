import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from churn_utils import load_data, risk_category

ROOT = Path(__file__).parent
st.set_page_config(page_title="Customer Churn Prediction System", layout="wide")

@st.cache_resource
def load_model():
    return (joblib.load(ROOT / "models/best_churn_model.joblib"),
            joblib.load(ROOT / "models/model_metadata.joblib"))

@st.cache_data
def load_tables():
    return (load_data(ROOT / "data/telco_customer_churn.csv"),
            pd.read_csv(ROOT / "reports/model_comparison.csv"),
            pd.read_csv(ROOT / "reports/feature_importance.csv"))

try:
    with st.spinner("Loading..."):
        model, meta = load_model()
        df, results, importance = load_tables()
except Exception as e:
    st.error(f"Files load nahi hui: {e}. Folder structure aur library versions check karein.")
    st.stop()

threshold = meta["threshold"]
st.title("Customer Churn Prediction System")
page = st.sidebar.radio("Navigation", ["Home", "Data Analysis", "Predict Churn", "Model Performance"])

def churn_by(col, data):
    g = data.assign(rate=(data.Churn == "Yes") * 100).groupby(col, observed=False)["rate"].mean().reset_index()
    st.plotly_chart(px.bar(g, x=col, y="rate", title=f"Churn % by {col}"))

if page == "Home":
    st.write("Churn matlab customer ka service chhod dena. Ye app customer details se churn ka risk "
             "estimate karta hai, taaki business time par retention action le sake.")
    n, c = len(df), int((df.Churn == "Yes").sum())
    for col, (label, value) in zip(st.columns(4), [("Total customers", n), ("Churned", c),
                                   ("Not churned", n - c), ("Churn rate", f"{c / n:.1%}")]):
        col.metric(label, value)
    st.write("**Dataset:** IBM Telco Customer Churn (sample dataset).")
    st.write("**Algorithms:** " + ", ".join(results.Model))
    st.info(f"Selected model: {meta['model_name']} (threshold {threshold:.2f})")

elif page == "Data Analysis":
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.pie(df, names="Churn", title="Churn distribution (%)"))
        for col in ["Contract", "PaymentMethod", "InternetService"]:
            st.plotly_chart(px.histogram(df, x=col, title=f"{col} distribution"))
    with b:
        for col in ["MonthlyCharges", "tenure"]:
            st.plotly_chart(px.histogram(df, x=col, color="Churn", nbins=30, title=f"{col} vs churn"))
        churn_by("Contract", df)
        churn_by("PaymentMethod", df)
    st.plotly_chart(px.bar(importance.head(12).iloc[::-1], x="Importance", y="Feature",
                           orientation="h", title="Feature importance (permutation)"))

elif page == "Predict Churn":
    st.session_state.setdefault("form_id", 0)
    k = st.session_state.form_id
    cats, typical = meta["categories"], meta["typical"]
    values = {}
    with st.form(f"form{k}"):
        cols = st.columns(3)
        for i, f in enumerate(meta["features"]):
            box, key = cols[i % 3], f"{f}{k}"
            if f == "SeniorCitizen":
                values[f] = int(box.selectbox("Senior citizen", ["No", "Yes"], key=key) == "Yes")
            elif f == "tenure":
                values[f] = box.number_input("Tenure (months)", 0, 72, int(typical[f]), key=key)
            elif f == "MonthlyCharges":
                values[f] = box.number_input("Monthly charges", 0.0, 200.0, float(typical[f]), key=key)
            elif f == "TotalCharges":
                values[f] = box.number_input("Total charges", 0.0, 10000.0, float(typical[f]), key=key)
            else:
                values[f] = box.selectbox(f, cats[f], index=cats[f].index(typical[f]), key=key)
        submitted = st.form_submit_button("Predict Churn", type="primary")
    if st.button("Reset form"):
        st.session_state.form_id += 1
        st.rerun()

    if submitted:
        errors = []
        no_net = values["InternetService"] == "No"
        addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        if any((values[a] == "No internet service") != no_net for a in addons):
            errors.append("Internet service aur add-on services match nahi kar rahe. InternetService 'No' ho to "
                          "sab add-ons 'No internet service' rakhein, warna Yes/No.")
        if (values["MultipleLines"] == "No phone service") != (values["PhoneService"] == "No"):
            errors.append("PhoneService aur MultipleLines match nahi kar rahe.")
        if values["tenure"] > 0 and values["TotalCharges"] == 0:
            errors.append("Tenure 0 se zyada hai to Total charges 0 nahi ho sakta.")
        if errors:
            for e in errors:
                st.error(e)
            st.stop()

        row = pd.DataFrame([values])[meta["features"]]
        prob = float(model.predict_proba(row)[0, 1])
        churn = prob >= threshold
        risk = risk_category(prob, threshold)
        a, b, c = st.columns(3)
        a.metric("Churn prediction", "Yes" if churn else "No")
        b.metric("Churn probability", f"{prob:.1%}")
        c.metric("Risk category", risk)
        (st.error if churn else st.success)(
            f"Result: {'Churn' if churn else 'Not Churn'}. Probability {prob:.1%} decision threshold "
            f"{threshold:.0%} se {'upar ya barabar' if churn else 'neeche'} hai.")
        st.caption(f"Low: < {threshold:.0%}. High: >= {max(0.6, threshold):.0%}. Medium: beech mein.")

        effects = {}
        for f in meta["features"]:
            changed = row.copy()
            changed[f] = changed[f].astype(object)
            changed.loc[0, f] = meta["typical"][f]
            effects[f] = prob - float(model.predict_proba(changed.infer_objects())[0, 1])
        top = pd.Series(effects).sort_values(key=abs, ascending=False).head(6).iloc[::-1]
        st.subheader("Is prediction par asar")
        st.plotly_chart(go.Figure(go.Bar(x=top.values * 100, y=top.index, orientation="h")))
        st.caption("Har feature ko typical value se badalne par probability ka farq (points). "
                   "Positive = risk badhata hai. Ye causation saabit nahi karta.")

else:
    st.dataframe(results.round(3), hide_index=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    st.plotly_chart(px.bar(results.melt("Model", metrics), x="variable", y="value", color="Model", barmode="group"))
    roc, prc = go.Figure(), go.Figure()
    for name, cur in meta["curves"].items():
        roc.add_scatter(x=cur["fpr"], y=cur["tpr"], name=name)
        prc.add_scatter(x=cur["recall"], y=cur["precision"], name=name)
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    prc.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(roc)
    st.plotly_chart(prc)
    name = st.selectbox("Confusion matrix for", results.Model)
    st.plotly_chart(px.imshow(meta["curves"][name]["cm"], text_auto=True, x=["Not Churn", "Churn"],
                              y=["Not Churn", "Churn"], labels={"x": "Predicted", "y": "Actual"}))
