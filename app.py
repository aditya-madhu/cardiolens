"""CardioLens: an educational analytics and explainable classification app.

Run with ``streamlit run app.py``. The application reads bundled artifacts;
it never retrains models on a visitor's request or sends inputs to an API.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from cardiolens.ml import load_dataset, load_report, predict_record, explain_record
from cardiolens.schema import FEATURE_SPECS, FEATURE_GROUPS, ALL_FEATURES
from cardiolens.ui import (
    NAVY, TEAL, CORAL, BLUE, MUTED, PALETTE, inject_styles, brand, page_header,
    hero, metric, section, card, notice, plot, label_donut,
)

ROOT = Path(__file__).resolve().parent
PAGES = ["Overview", "Data Explorer", "Prediction Studio", "Model Lab", "Feature Study", "About"]
LABEL_NAMES = {0: "Label 0 · no disease", 1: "Label 1 · disease present"}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "brier": "Brier score"}

st.set_page_config(page_title="CardioLens · Data, explained", page_icon="🫀", layout="wide", initial_sidebar_state="auto")
inject_styles()


@st.cache_data(show_spinner=False)
def data():
    return load_dataset()


@st.cache_data(show_spinner=False)
def report_data():
    return load_report()


@st.cache_data(show_spinner=False)
def test_predictions():
    return pd.read_csv(ROOT / "artifacts" / "test_predictions.csv.gz")


@st.cache_data(show_spinner=False)
def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


def nav_to(page):
    st.session_state["workspace"] = page


def percentage(value, digits=1):
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}%}"


def number(value, digits=3):
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def metric_row(items):
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        with col:
            metric(label, value, note)


def group_rate(frame, column):
    result = frame.groupby(column, observed=True, dropna=False)["heart_disease"].agg(["mean", "size"]).reset_index()
    return result.rename(columns={"mean": "Label 1 share", "size": "Records"})


def age_bands(frame):
    result = frame.copy()
    result["Age group"] = pd.cut(result.age, bins=[28,39,49,59,69,80], labels=["29–39","40–49","50–59","60–69","70–80"])
    return result


def plot_rate(frame, column, key):
    grouped = group_rate(frame, column)
    fig = px.bar(grouped, x=column, y="Label 1 share", custom_data=["Records"], color_discrete_sequence=[TEAL])
    fig.update_traces(marker_line_width=0, width=.56,
        hovertemplate="%{x}<br>Label 1: %{y:.1%}<br>Records: %{customdata[0]:,}<extra></extra>")
    fig.update_yaxes(range=[0,1], tickformat=".0%", title="Share labeled 1")
    fig.update_xaxes(title=FEATURE_SPECS.get(column, {}).get("label", column))
    plot(fig, key=key, legend=False)


def render_overview(df, report):
    hero()
    selected = report["selected"]
    metric_row([
        ("Synthetic records", f"{len(df):,}", "The complete uploaded dataset"),
        ("Input features", str(len(ALL_FEATURES)), "Lifestyle, history & measurements"),
        ("Selected model ROC-AUC", number(selected["test_metrics"]["roc_auc"]), "Measured on the untouched test set"),
        ("Missing values", f"{int(df.isna().sum().sum()):,}", "No exact duplicate rows detected"),
    ])
    left, right = st.columns([1.65,1], gap="large")
    with left:
        section("Ages across the dataset", "Full dataset · 100,000 records")
        grouped = df.groupby(["age", "heart_disease"]).size().reset_index(name="Records")
        grouped["Dataset label"] = grouped.heart_disease.map({0:"Label 0",1:"Label 1"})
        fig = px.area(grouped, x="age", y="Records", color="Dataset label", color_discrete_map={"Label 0":TEAL,"Label 1":CORAL})
        fig.update_xaxes(title="Age (years)")
        fig.update_traces(line_width=1.7)
        plot(fig, key="overview_age", height=310)
    with right:
        section("The target, at a glance")
        counts = df.heart_disease.value_counts()
        plot(label_donut(int(counts.get(0,0)), int(counts.get(1,0))), key="overview_target", height=310)
    notice("This is an educational exploration of synthetic data. A prediction describes the dataset label; it is not a diagnosis or a forecast of a future heart event.")
    section("Explore through three lenses", "Choose where to begin")
    for col, title, body, page, idx in zip(st.columns(3),
        ["Find the patterns", "Try a prediction", "Look inside the models"],
        ["Filter profiles and compare how label proportions vary across different groups.",
         "Start with a synthetic example and see which inputs influenced the model output.",
         "Compare measured performance, probability calibration, and feature groups."],
        ["Data Explorer", "Prediction Studio", "Model Lab"], ["01","02","03"]):
        with col:
            card(title, body, idx)
            st.button(f"Open {page}", key=f"open_{page}", on_click=nav_to, args=(page,), width="stretch")


def reset_filters(df):
    st.session_state["filter_age"] = (int(df.age.min()),int(df.age.max()))
    for column, key in [("sex","filter_sex"),("smoking_status","filter_smoking"),("physical_activity","filter_activity"),("income_level","filter_income")]:
        st.session_state[key] = FEATURE_SPECS[column]["options"]
    st.session_state["filter_target"] = [0,1]


def render_explorer(df, report):
    page_header("Explore the dataset", "Patterns, with context.", "Filter synthetic records, compare groups, and inspect the data behind each chart.")
    c1,c2,c3 = st.columns(3)
    with c1:
        ages = st.slider("Age range", int(df.age.min()), int(df.age.max()), (int(df.age.min()),int(df.age.max())), key="filter_age")
    with c2:
        sexes = st.multiselect("Recorded sex", FEATURE_SPECS["sex"]["options"], default=FEATURE_SPECS["sex"]["options"], key="filter_sex")
    with c3:
        smoking = st.multiselect("Smoking status", FEATURE_SPECS["smoking_status"]["options"], default=FEATURE_SPECS["smoking_status"]["options"], key="filter_smoking")
    with st.expander("More filters"):
        d1,d2,d3 = st.columns(3)
        with d1:
            activity = st.multiselect("Physical activity", FEATURE_SPECS["physical_activity"]["options"], default=FEATURE_SPECS["physical_activity"]["options"], key="filter_activity")
        with d2:
            income = st.multiselect("Income category", FEATURE_SPECS["income_level"]["options"], default=FEATURE_SPECS["income_level"]["options"], key="filter_income")
        with d3:
            targets = st.multiselect("Dataset label", [0,1], default=[0,1], format_func=lambda x:LABEL_NAMES[x], key="filter_target")
    filtered = df.loc[df.age.between(*ages) & df.sex.isin(sexes) & df.smoking_status.isin(smoking) & df.physical_activity.isin(activity) & df.income_level.isin(income) & df.heart_disease.isin(targets)]
    st.caption(f"Showing {len(filtered):,} of {len(df):,} records. Every chart below uses the current filters.")
    if filtered.empty:
        st.info("No records match these filters. Widen your selection or reset the filters to explore the full dataset.")
        st.button("Reset filters", on_click=reset_filters, args=(df,), key="reset_empty_filters")
        return
    metric_row([
        ("Filtered records",f"{len(filtered):,}",percentage(len(filtered)/len(df))+" of the full dataset"),
        ("Label 1 share",percentage(filtered.heart_disease.mean()),"Within the current selection"),
        ("Median age",f"{filtered.age.median():.0f}","Years"),
        ("Median BMI",f"{filtered.bmi.median():.1f}","kg/m² · descriptive statistic"),
    ])
    left,right = st.columns(2, gap="large")
    with left:
        section("Compare groups")
        comparison = st.selectbox("Group records by", ["physical_activity","smoking_status","sex","income_level","region","resting_ecg","st_slope"], format_func=lambda x:FEATURE_SPECS[x]["label"], key="explorer_group")
        plot_rate(filtered, comparison, "explorer_rate")
    with right:
        section("Explore a distribution")
        numeric = st.selectbox("Measurement", ["age","bmi","cholesterol","resting_bp","sleep_hours","stress_level","avg_resting_hr","hrv_score"], format_func=lambda x:FEATURE_SPECS[x]["label"], key="explorer_numeric")
        # Pre-aggregate bins to keep the browser payload small for 100,000 rows.
        edges = np.histogram_bin_edges(df[numeric],bins=24)
        centers = (edges[:-1]+edges[1:])/2
        fig=go.Figure()
        for label,color in [(0,TEAL),(1,CORAL)]:
            counts,_ = np.histogram(filtered.loc[filtered.heart_disease==label,numeric],bins=edges)
            fig.add_bar(x=centers,y=counts,name=f"Label {label}",marker_color=color,width=(edges[1]-edges[0])*.9,
                        hovertemplate="Value: %{x:.1f}<br>Records: %{y:,}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title=FEATURE_SPECS[numeric]["label"])
        fig.update_yaxes(title="Records")
        plot(fig,key="explorer_distribution")
    st.caption("These are associations in generated data. Differences between groups do not establish causes or treatment effects.")
    section("The records behind the charts", "Preview limited to the first 500 matching rows")
    st.dataframe(filtered.head(500), hide_index=True, width="stretch", height=315)
    b1,b2,_ = st.columns([1.2,1,2])
    with b1:
        st.download_button("Download filtered CSV", data=csv_bytes(filtered), file_name="cardiolens_filtered_records.csv", mime="text/csv", width="stretch")
    with b2:
        st.button("Reset filters", on_click=reset_filters, args=(df,), key="reset_filters", width="stretch")


def field_widget(name):
    spec = FEATURE_SPECS[name]
    key = f"input_{name}"
    label = spec["label"] + (f" ({spec['unit']})" if spec.get("unit") else "")
    if spec["kind"] == "category":
        return st.selectbox(label, spec["options"], key=key, help=spec.get("help") or None)
    if spec["kind"] == "binary":
        return st.selectbox(label, [0,1], format_func=lambda v:"0 · Absent" if v==0 else "1 · Present", key=key, help=spec["help"])
    if spec["kind"] == "integer":
        return st.number_input(label, min_value=int(spec["min"]), max_value=int(spec["max"]), step=1, key=key, help=spec["help"])
    return st.number_input(label, min_value=float(spec["min"]), max_value=float(spec["max"]), step=float(spec["step"]), format="%.1f", key=key, help=spec["help"])


def render_prediction(df, report):
    page_header("Prediction studio", "A prediction you can inspect.", "Choose a synthetic example, adjust its inputs, and explore how the model responds.")
    examples = report.get("examples",[])
    if not examples:
        examples = [{"id":f"example_{i}","label":f"Example {i+1:02d}","record":df.iloc[idx][ALL_FEATURES].to_dict()} for i,idx in enumerate([0,2,29,70])]
    example_names = [x.get("label",f"Example {i+1:02d}") for i,x in enumerate(examples)]
    # Streamlit removes widget keys when their page is not rendered. Preserve
    # a separate draft so returning to this page never shows minimum defaults
    # alongside a result calculated from another profile.
    if "example_profile" not in st.session_state:
        st.session_state["example_profile"] = st.session_state.get("_example_index",0)
    selected_example = st.selectbox("Load an example profile", range(len(examples)), format_func=lambda i:example_names[i], key="example_profile")
    st.session_state["_example_index"] = selected_example
    selected_id = examples[selected_example]["id"]
    changed_example = st.session_state.get("_loaded_example") != selected_id
    missing_widgets = any(f"input_{name}" not in st.session_state for name in ALL_FEATURES)
    if changed_example or missing_widgets:
        record = examples[selected_example]["record"] if changed_example else st.session_state.get("_prediction_draft",examples[selected_example]["record"])
        for name,spec in FEATURE_SPECS.items():
            value=record[name]
            st.session_state[f"input_{name}"] = int(value) if spec["kind"] in ["integer","binary"] else float(value) if spec["kind"]=="number" else str(value)
        st.session_state["_loaded_example"] = selected_id
        if changed_example:
            st.session_state.pop("prediction_result",None)
            st.session_state.pop("prediction_explanation",None)
    st.caption("All starting profiles come from the synthetic dataset. Input bounds follow observed values, not clinical reference ranges.")
    with st.form("prediction_form", clear_on_submit=False):
        tabs=st.tabs(["Profile","Lifestyle","History","Clinical","Heart rate"])
        groups=list(FEATURE_GROUPS)
        inputs={}
        for tab, group in zip(tabs, groups):
            with tab:
                columns=st.columns(3)
                for idx,name in enumerate(FEATURE_GROUPS[group]):
                    with columns[idx%3]:
                        inputs[name]=field_widget(name)
        st.markdown("")
        submit=st.form_submit_button("Explain prediction", type="primary", width="stretch")
    st.session_state["_prediction_draft"] = dict(inputs)
    if submit:
        try:
            with st.spinner("Evaluating the profile and its model explanation…"):
                result=predict_record(inputs)
                explanation=explain_record(inputs)
            st.session_state["prediction_result"]=result
            st.session_state["prediction_explanation"]=explanation
            st.session_state["prediction_record"]=inputs
        except ValueError as exc:
            st.error(str(exc))
            return
    result=st.session_state.get("prediction_result")
    if result is None:
        notice("The demo estimates a synthetic dataset label. It does not diagnose disease, predict a future heart attack, or recommend treatment.")
        return
    section("Your model result", "From the last submitted inputs")
    metric_row([
        ("Probability of label 1",percentage(result["probability"]),"Calibrated model estimate"),
        ("Predicted label",str(result["predicted_label"]),LABEL_NAMES[result["predicted_label"]].split(" · ")[1]),
        ("Decision threshold",percentage(result.get("threshold",.5),0),"Educational default; not a clinical cutoff"),
    ])
    st.caption(f"Model: {result.get('model_name',report['selected']['name'])}. The displayed percentage is the probability of the generated label, not an independently validated medical risk.")
    explanation=st.session_state["prediction_explanation"]
    contributions=pd.DataFrame(explanation["contributions"])
    contributions["magnitude"]=contributions.contribution.abs()
    top=contributions.nlargest(10,"magnitude").sort_values("contribution")
    left,right=st.columns([1.7,1],gap="large")
    with left:
        section("What shaped this output?", "Largest input contributions")
        fig=go.Figure(go.Bar(x=top.contribution,y=top.label,orientation="h",marker_color=[CORAL if x>0 else TEAL for x in top.contribution],
            customdata=top[["value"]].astype(str).values,
            hovertemplate="%{y}<br>Value: %{customdata[0]}<br>Contribution: %{x:.4f}<extra></extra>"))
        fig.add_vline(x=0,line_color="#9eacb8",line_width=1)
        space=explanation.get("output_space","model score")
        fig.update_xaxes(title=f"SHAP contribution · {space}")
        fig.update_yaxes(title="",automargin=True)
        plot(fig,key="prediction_shap",height=400,legend=False)
    with right:
        section("Reading the explanation")
        card("Toward label 1", "Coral bars push the underlying model output toward the positive label.")
        card("Toward label 0", "Teal bars push it toward the negative label. Bar length shows contribution size.")
        card("A model explanation", "These contributions describe this model's computation. They do not establish medical causes or predict the effect of changing a habit.")
    st.caption(explanation.get("note","SHAP explains the underlying model before probability calibration."))
    with st.expander("Explanation details and all inputs"):
        st.write({"Explanation method":explanation.get("method","SHAP"),"Output space":explanation.get("output_space"),"Baseline":explanation.get("base_value"),"Baseline + contributions":explanation.get("prediction_value"),"Uncalibrated probability":explanation.get("raw_probability"),"Calibrated probability":explanation.get("calibrated_probability")})
        display_contributions=contributions[["label","value","contribution"]].copy()
        display_contributions["value"]=display_contributions["value"].astype(str)
        st.dataframe(display_contributions.rename(columns={"label":"Input","value":"Submitted value","contribution":"Contribution"}),hide_index=True,width="stretch")
    download={"inputs":st.session_state["prediction_record"],"prediction":result,"explanation":explanation,"scope":"Educational synthetic-label classification; not a diagnosis or future risk estimate."}
    st.download_button("Download this explanation",json.dumps(download,indent=2,default=str),"cardiolens_prediction.json","application/json")


def metrics_table(models, selected_key=None):
    rows=[]
    for model in models:
        row={"Model":model.get("name",model.get("label",model["key"]))}
        if selected_key:
            row["Selected"]="✓" if model["key"]==selected_key else ""
        for key,label in METRIC_LABELS.items():
            row[label]=model["test_metrics"].get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def show_metric_table(frame):
    st.dataframe(frame.style.format({"Accuracy":"{:.1%}","Precision":"{:.1%}","Recall":"{:.1%}","F1":"{:.3f}","ROC-AUC":"{:.3f}","Brier score":"{:.4f}"},na_rep="—"),hide_index=True,width="stretch")


def roc_plot(entries, key):
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(color="#bcc8d2",dash="dash"),name="Chance",hoverinfo="skip"))
    for item,color in zip(entries,PALETTE):
        curve=item["curves"]["roc"]
        name=item.get("name",item.get("label",item.get("key","Model")))
        fig.add_trace(go.Scatter(x=curve["fpr"],y=curve["tpr"],name=name,mode="lines",line=dict(color=color,width=2.4),hovertemplate="False positive rate: %{x:.1%}<br>True positive rate: %{y:.1%}<extra>%{fullData.name}</extra>"))
    fig.update_xaxes(title="False positive rate",range=[0,1],tickformat=".0%")
    fig.update_yaxes(title="True positive rate",range=[0,1.02],tickformat=".0%")
    plot(fig,key=key,height=355)


def calibration_plot(entries,key):
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(color="#bcc8d2",dash="dash"),name="Perfect calibration",hoverinfo="skip"))
    for item,color in zip(entries,PALETTE):
        curve=item["curves"]["calibration"]
        fig.add_trace(go.Scatter(x=curve["mean_predicted"],y=curve["observed_fraction"],mode="lines+markers",name=item.get("name",item.get("label","Model")),line=dict(color=color,width=2.2),marker_size=6,hovertemplate="Predicted: %{x:.1%}<br>Observed label 1: %{y:.1%}<extra>%{fullData.name}</extra>"))
    fig.update_xaxes(title="Mean predicted probability",range=[0,1],tickformat=".0%")
    fig.update_yaxes(title="Observed label 1 share",range=[0,1],tickformat=".0%")
    plot(fig,key=key,height=355)


def render_model_lab(df,report):
    page_header("Model lab", "Performance you can examine.", "Compare the models, inspect their mistakes, and explore how a decision threshold changes the result.")
    selected=report["selected"]
    metric_row([
        ("Selected model",selected["name"],"Chosen using validation ROC-AUC"),
        ("Test records",f"{report['splits']['sizes']['test']:,}","Held out from fitting and selection"),
        ("ROC-AUC",number(selected["test_metrics"]["roc_auc"]),"Higher means better ranking"),
        ("Brier score",number(selected["test_metrics"]["brier"],4),"Lower means better probability error"),
    ])
    tab1,tab2,tab3=st.tabs(["Model comparison","Threshold explorer","Subgroup review"])
    with tab1:
        section("The candidate models", "Untouched test-set results")
        show_metric_table(metrics_table(report["models"],selected["key"]))
        st.caption("Candidate rows describe their native probabilities. The selected model's calibrated result is shown separately below; selection happened before test evaluation.")
        section("Selected model after calibration")
        show_metric_table(metrics_table([dict(selected,key="selected",name=selected["name"]+" · calibrated")]))
        left,right=st.columns(2,gap="large")
        with left:
            section("Ranking performance")
            roc_plot(report["models"],"lab_roc")
        with right:
            section("Probability calibration")
            selected_raw=next(x for x in report["models"] if x["key"]==selected["key"])
            calibration_plot([dict(selected_raw,name="Before calibration"),dict(selected,name="After calibration")],"lab_calibration")
        st.caption("Calibration compares a group's average predicted probability with its observed label frequency. Even good calibration here describes this synthetic dataset only.")
        with st.expander("How the evaluation was designed"):
            sizes=report["splits"]["sizes"]
            st.write(pd.DataFrame([{"Partition":k.title(),"Records":v} for k,v in sizes.items()]))
            st.write(selected["selection_rule"])
            st.write(f"Calibration: {selected['calibration_method']}")
            st.caption("Preprocessing is fitted only on training data. Test labels do not select the model or fit calibration. The threshold explorer below is descriptive; it does not retune the deployed model.")
    with tab2:
        section("Explore a decision threshold")
        st.write("The probability stays the same. The threshold decides which scores become label 1.")
        threshold=st.slider("Decision threshold",0.05,0.95,.5,.01,key="decision_threshold",format="%.2f")
        test=test_predictions()
        actual=test.actual.to_numpy()
        predicted=(test.selected_probability.to_numpy()>=threshold).astype(int)
        matrix=confusion_matrix(actual,predicted,labels=[0,1])
        tn,fp,fn,tp=matrix.ravel()
        metric_row([
            ("Precision",percentage(precision_score(actual,predicted,zero_division=0)),"Correct among predicted positives"),
            ("Recall",percentage(recall_score(actual,predicted,zero_division=0)),"Positives correctly identified"),
            ("False positives",f"{fp:,}","Label 0 predicted as label 1"),
            ("False negatives",f"{fn:,}","Label 1 predicted as label 0"),
        ])
        left,right=st.columns([1,1],gap="large")
        with left:
            section("Confusion matrix")
            fig=go.Figure(go.Heatmap(z=matrix,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],text=matrix,texttemplate="%{text:,}",textfont=dict(size=22,color="#10243A"),colorscale=[[0,"#edf5f2"],[1,"#83C9BE"]],showscale=False,hovertemplate="%{y} → %{x}<br>%{z:,} records<extra></extra>",xgap=5,ygap=5))
            fig.update_yaxes(autorange="reversed")
            plot(fig,key="threshold_confusion",height=310,legend=False)
        with right:
            section("Understanding the tradeoff")
            card("Lower the threshold", "More records are predicted as label 1. Recall generally rises, while the number of false positives can increase.")
            card("Raise the threshold", "Fewer records are predicted as label 1. False positives generally fall, while more label 1 records can be missed.")
            st.caption("This is a learning tool, not a recommendation for a clinical operating threshold.")
    with tab3:
        section("Inspect performance across groups")
        grouping=st.selectbox("Compare by",["sex","age_band","income_level"],format_func=lambda x:{"sex":"Recorded sex","age_band":"Age group","income_level":"Income category"}[x],key="subgroup_column")
        subgroups=pd.DataFrame(report["subgroups"][grouping])
        rename={"group":"Group","n":"Records","positive_rate":"Label 1 share","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1","roc_auc":"ROC-AUC","brier":"Brier score"}
        table=subgroups.rename(columns=rename)
        st.dataframe(table.style.format({"Label 1 share":"{:.1%}","Accuracy":"{:.1%}","Precision":"{:.1%}","Recall":"{:.1%}","F1":"{:.3f}","ROC-AUC":"{:.3f}","Brier score":"{:.4f}"},na_rep="—"),hide_index=True,width="stretch")
        long=subgroups.melt(id_vars=["group","n"],value_vars=["precision","recall"],var_name="Metric",value_name="Score")
        long.Metric=long.Metric.str.title()
        fig=px.bar(long,x="group",y="Score",color="Metric",barmode="group",color_discrete_sequence=[TEAL,BLUE],custom_data=["n"])
        fig.update_yaxes(range=[0,1],tickformat=".0%")
        fig.update_xaxes(title="Group")
        fig.update_traces(hovertemplate="%{x}<br>%{y:.1%}<br>Group records: %{customdata[0]:,}<extra>%{fullData.name}</extra>")
        plot(fig,key="subgroup_plot",height=330)
        notice("Group differences are a starting point for inspection, not proof that a model is fair or unfair. These estimates come from synthetic records and depend on group size and label distribution.")
    st.download_button("Download evaluation report",json.dumps(report,indent=2),"cardiolens_model_report.json","application/json")


def render_feature_study(df,report):
    page_header("Feature study", "How much does each lens reveal?", "Compare the same model family trained on different input groups, using identical record splits.")
    sets=report["feature_sets"]
    for col,item in zip(st.columns(3),sets):
        with col:
            metric(item["label"],number(item["test_metrics"]["roc_auc"]),f"Test ROC-AUC · {item['n_features']} inputs")
    notice("This experiment measures information available in the generated dataset. A score difference does not establish the clinical value of a test or the effect of changing a lifestyle factor.")
    left,right=st.columns([1.4,1],gap="large")
    with left:
        section("Compare ranking performance")
        roc_plot(sets,"feature_roc")
    with right:
        section("A consistent comparison")
        family=sets[0].get("model_family","Same model family")
        card("Same model family",f"Each feature subset uses {family}, so the experiment changes the available inputs rather than switching algorithms.")
        card("Same record partitions", "Training, validation, calibration, and test records are shared across the experiment.")
        card("Combined means all 25 inputs", "The combined version also includes medical history, region, and income. It is broader than the simple union of the other two groups.")
    show_metric_table(metrics_table(sets))
    section("Which inputs does the selected model use?", "Validation-set permutation importance · 2,500 records")
    importance=pd.DataFrame(report["feature_importance"])
    top=importance.nlargest(12,"importance").sort_values("importance")
    fig=go.Figure(go.Bar(x=top.importance,y=top.label,orientation="h",marker_color=TEAL,error_x=dict(type="data",array=top["std"],color=BLUE,thickness=1),hovertemplate="%{y}<br>Mean ROC-AUC decrease: %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="Decrease in ROC-AUC when the input is shuffled")
    fig.update_yaxes(automargin=True)
    plot(fig,key="feature_importance",height=410,legend=False)
    st.caption("Permutation importance measures how much the score falls when one input is shuffled. Correlated inputs can share information, so a small value does not prove an input is unimportant.")
    with st.expander("See the exact feature groups"):
        for item in sets:
            st.markdown(f"**{item['label']}** · {item['n_features']} inputs")
            st.write(", ".join(FEATURE_SPECS[x]["label"] for x in item["features"]))


def render_about(df,report):
    page_header("About this project", "A thoughtful scope. A clear record.", "What the dataset represents, how the app works, and where its conclusions stop.")
    left,right=st.columns([1.7,1],gap="large")
    with left:
        st.markdown("### What CardioLens does")
        st.write("CardioLens is an educational portfolio project for exploring structured data and inspecting machine-learning models. It classifies the existing `heart_disease` label in a dataset of generated health profiles.")
        st.markdown("### Dataset provenance")
        st.write("The uploaded file contains 100,000 rows, 25 inputs, and one binary target. Matching public source documentation describes generated demographics, lifestyle variables, clinical measurements, and labels constructed with a logistic model. Those documented assumptions shape the relationships a model can learn here.")
        st.link_button("View matching dataset documentation","https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026")
        st.markdown("### How to interpret a prediction")
        st.write("Label 0 means no disease and label 1 means disease present according to the matching source documentation. A predicted probability is a model estimate of that generated label. The data has no dated follow-up outcomes, so it cannot support a ten-year risk estimate or a forecast of a future event.")
        st.markdown("### Input handling")
        st.write("The app validates inputs against the dataset's observed ranges and categories. Values entered in the form remain in the current app session; this application does not write them to a file or send them to an external prediction service.")
    with right:
        card("100,000 records", "A large practice dataset with no detected missing cells or exact duplicate rows. Completeness does not establish real-world validity.")
        card("No patient timeline", "There are no patient identifiers, event dates, or follow-up intervals. Heart-rate fields are static summaries, not live monitoring data.")
        card("No medical decisions", "The app is for learning and demonstrating analytics. It is not validated for diagnosis, screening, treatment, or personal medical risk assessment.")
    section("Field guide", "Observed bounds are not clinical reference ranges")
    dictionary=[]
    for key,spec in FEATURE_SPECS.items():
        allowed=", ".join(map(str,spec["options"])) if "options" in spec else f"{spec['min']}–{spec['max']}"
        dictionary.append({"Column":key,"Meaning":spec["label"],"Group":spec["group"],"Allowed values":allowed,"Unit / scale":spec.get("unit",""),"Notes":spec.get("help","")})
    st.dataframe(pd.DataFrame(dictionary),hide_index=True,width="stretch",height=390)
    with st.expander("Reproducibility and sources"):
        st.write(f"Dataset SHA-256: `{report['dataset']['sha256']}`")
        st.write(f"Split seed: `{report['splits']['seed']}`")
        st.write("Training and evaluation details are included in the downloadable report and project source. Model fitting occurs offline; the app loads the trained artifacts.")
        st.markdown("- [Scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html)\n- [Scikit-learn: probability calibration](https://scikit-learn.org/stable/modules/calibration.html)\n- [SHAP documentation](https://shap.readthedocs.io/en/latest/)\n- [Streamlit documentation](https://docs.streamlit.io/)")
        st.download_button("Download field guide",pd.DataFrame(dictionary).to_csv(index=False),"cardiolens_field_guide.csv","text/csv")


with st.sidebar:
    brand()
    st.markdown('<div class="cl-nav-label">WORKSPACE</div>',unsafe_allow_html=True)
    page=st.radio("Workspace",PAGES,key="workspace",label_visibility="collapsed")
    st.markdown('<div class="cl-sidebar-note"><span class="cl-sidebar-dot"></span>100,000 synthetic profiles<br>Built to explore. Designed to explain.<br><br>Educational project<br>Not a medical assessment.</div>',unsafe_allow_html=True)

try:
    df=data()
    report=report_data()
except (FileNotFoundError, OSError) as exc:
    page_header("Project setup", "Trained artifacts are required.", "The app could not find its bundled data or model report.")
    st.error("Restore the data and artifacts folders from the complete project download, or run the training command described in the README.")
    with st.expander("Setup detail"):
        st.code(str(exc))
    st.stop()

RENDERERS={"Overview":render_overview,"Data Explorer":render_explorer,"Prediction Studio":render_prediction,"Model Lab":render_model_lab,"Feature Study":render_feature_study,"About":render_about}
RENDERERS[page](df,report)
st.markdown('<div class="cl-footer">CardioLens · Data, explained. &nbsp; Synthetic dataset · Educational machine learning</div>',unsafe_allow_html=True)
