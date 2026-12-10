from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.pain_features import classify_phenotype, pain_features, peak_stratum
from utils.prediction import load_parameters, predict_probability


ASSETS = Path(__file__).resolve().parent / "assets"
NAVY, BLUE, TEAL = "#163B55", "#277DA1", "#2A9D8F"
PALETTE = (BLUE, "#675F9F", "#168477", "#B36039", "#587185", "#B34D69")
FIXED, DISCHARGE = "LM48_fixed_120h", "LM48_repeated"
M3, M6, M7 = "M3_clinical_prior", "M6_full", "M7_prior_frequency"
ENDPOINTS = {
    FIXED: ("Hours 48–120", "入院后 48–120 小时"),
    DISCHARGE: ("Hour 48 to discharge", "入院 48 小时后至出院"),
}
FEATURES = {
    "twa48": ("TWA-NRS", "时间加权 NRS"),
    "peak48": ("Peak NRS", "峰值 NRS"),
    "sd48": ("NRS SD", "NRS 标准差"),
    "masd48": ("MASD", "相邻评分平均绝对差"),
    "nge448": ("NRS ≥4 count", "NRS ≥4 次数"),
}
DISCLAIMER = "Research use only. Not for stand-alone clinical decision-making."


def tr(en, zh):
    return zh if st.session_state.get("language") == "中文" else en


@st.cache_data
def table(name):
    return pd.read_csv(ASSETS / f"{name}.csv")


def heading(title, description):
    st.html(f'<div class="page-intro"><h1>{title}</h1><p>{description}</p></div>')


def metric(label, value, detail=""):
    st.html(f'<div class="stat"><div>{label}</div><strong>{value}</strong><small>{detail}</small></div>')


def chart(fig, x_title, y_title, *, height=315):
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#40576A"),
        margin=dict(l=12, r=12, t=16, b=10), hoverlabel=dict(bgcolor="white"),
        legend=dict(orientation="h", x=0, y=-0.24, font=dict(size=11)),
        xaxis=dict(title=x_title, gridcolor="#EAF0F5", zerolinecolor="#D8E3EB", automargin=True),
        yaxis=dict(title=y_title, gridcolor="#EAF0F5", zerolinecolor="#D8E3EB", automargin=True),
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def home(calculator_page):
    cohort = table("cohort").set_index("step")["N"]
    n_study = cohort["eligible"]
    n_landmark = cohort["valid_48h_distinct_times_and_span"]
    n_val = cohort["validation_LM48"]
    auc = table("validation").query("scope == @DISCHARGE and Model == @M3").iloc[0].AUC
    description = tr("Estimate repeated rescue opioid use from the first 48 hours of admission.",
                     "使用入院后首 48 小时的临床记录，估计后续重复补救阿片镇痛的概率。")
    st.html(
        '<section class="hero"><div class="hero-content">'
        f'<p>{tr("HERPES ZOSTER PAIN RISK ASSESSMENT", "带状疱疹疼痛风险评估")}</p>'
        '<h1>HZ-Pain<br>Navigator</h1>'
        f'<div>{description}</div>'
        '</div><div class="hero-art" aria-hidden="true"><i></i><i></i><i></i></div></section>'
    )
    with st.container(key="home-action"):
        if st.button(tr("Open risk calculator →", "进入风险预测 →"), type="primary"):
            st.switch_page(calculator_page)
    a, b, c = st.columns(3)
    with a:
        metric(tr("Study cohort", "研究样本"), f"{n_study:,}", tr("Eligible adults", "符合纳入条件的成人"))
    with b:
        metric(tr("48-hour landmark cohort", "48 小时界标队列"), f"{n_landmark:,}",
               tr(f"{n_val} in temporal validation", f"其中 {n_val} 人用于时间验证"))
    with c:
        metric(tr("M3 temporal-validation AUROC", "M3 时间验证 AUROC"), f"{auc:.3f}",
               tr("Hour 48 to discharge", "入院 48 小时后至出院"))


def risk_card(scope, probability, unavailable):
    shown = f"{probability:.1%}" if probability is not None else "—"
    status = (tr("Model unavailable", "模型不可用") if unavailable else
              tr("Predicted probability", "预测概率") if probability is not None else
              tr("Awaiting calculation", "等待计算"))
    progress = ""
    if probability is not None:
        progress = (f'<div class="risk-track" role="progressbar" aria-label="{tr(*ENDPOINTS[scope])}" '
                    f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{probability * 100:.1f}">'
                    f'<div style="width:{probability * 100:.4f}%"></div></div>')
    st.html(f'<div class="risk-card"><div>{tr(*ENDPOINTS[scope])}</div>'
            f'<strong>{shown}</strong><small>{status}</small>{progress}</div>')


def risk_select(label, options, key, format_func, default=None):
    # Reset the displayed option labels on locale changes while retaining the codes.
    choices = st.session_state.setdefault("risk_choices", {})
    previous = choices.get(key, default)
    value = st.selectbox(
        label, options, index=options.index(previous) if previous in options else None,
        key=f"{key}_{tr('en', 'zh')}", format_func=format_func, disabled=not options,
    )
    choices[key] = value
    return value


def calculator():
    heading(tr("Risk calculator", "风险预测"),
            tr("For adults hospitalized with acute herpes zoster, assessed at the 48-hour landmark.",
               "适用于急性带状疱疹住院成人，在入院满 48 小时时评估。"))
    ridge = load_parameters().get("ridge", {})
    fits_by_model = {model: {scope: ridge.get(scope, {}).get(model) for scope in ENDPOINTS}
                     for model in (M3, M6, M7)}
    options = [model for model, fits in fits_by_model.items() if any(fits.values())]
    left, right = st.columns([1.32, 1], gap="large")
    with left, st.container(border=True, key="risk-inputs"):
        st.subheader(tr("Patient inputs", "患者信息"))
        labels = {
            M3: tr("M3 · Quick prediction", "M3 · 快速预测"),
            M6: tr("M6 · Pain features and labs", "M6 · 疼痛特征与检验"),
            M7: tr("M7 · Assessment frequency", "M7 · 疼痛评估频次"),
        }
        model = risk_select(tr("Prediction model", "预测模型"), options, "risk_model",
                            labels.__getitem__, default=options[0] if options else None)
        with st.form("risk_form", border=False):
            a, b = st.columns(2)
            values = {}
            with a:
                values["Age"] = st.number_input(tr("Age (years)", "年龄（岁）"), 18, value=None, key="age")
                values["BMI"] = st.number_input(tr("BMI (kg/m²)", "BMI（kg/m²）"), 0.1, value=None,
                                                step=0.1, format="%.2f", key="bmi")
                values["Diabetes"] = binary(tr("Diabetes", "糖尿病"), "diabetes")
                values["Site_Head"] = binary(tr("Head, face or eye involvement", "头、面或眼部受累"), "site")
            with b:
                values["Gender"] = risk_select(tr("Sex", "性别"), [0, 1], "sex",
                                               lambda x: tr("Male", "男性") if x else tr("Female", "女性"))
                values["Disease_Duration_Days"] = st.number_input(
                    tr("Rash to admission (days)", "皮疹出现至入院（天）"), 0.0, 30.0,
                    value=None, step=0.5, key="duration",
                )
                values["Hypertension"] = binary(tr("Hypertension", "高血压"), "hypertension")
                values["n_res_0_48"] = st.number_input(tr("Rescue opioid doses, 0–48 h", "0–48 小时补救阿片镇痛次数"),
                                                      0, value=None, key="rescue_count")
            if model == M7:
                values["n48"] = st.number_input(tr("Valid NRS assessments, 0–48 h", "0–48 小时有效 NRS 评估次数"),
                                                2, value=None, key="nrs_count")
            required = list(values)
            if model == M6:
                st.markdown(f"**{tr('Pain features, 0–48 h', '0–48 小时疼痛特征')}**")
                for row in (("twa48", "peak48"), ("sd48", "masd48")):
                    for col, feature in zip(st.columns(2), row):
                        values[feature] = col.number_input(tr(*FEATURES[feature]), 0.0, 10.0, value=None,
                                                           step=0.1, format="%.3f", key=feature)
                        required.append(feature)
                st.markdown(f"**{tr('Laboratory results available by hour 48', '48 小时内可获得的检验结果')}**")
                st.caption(tr("Blank lab fields use the original training medians.",
                              "未填写的检验指标按原模型的训练中位数填补。"))
                labs = [
                    ("SIRI", "SIRI", "SIRI"), ("Ferritin", "Ferritin (ng/mL)", "铁蛋白（ng/mL）"),
                    ("Glucose", "Random glucose (mmol/L)", "随机血糖（mmol/L）"),
                    ("Albumin", "Albumin (g/L)", "白蛋白（g/L）"), ("D_Dimer", "D-dimer (mg/L)", "D-二聚体（mg/L）"),
                ]
                for i in range(0, len(labs), 2):
                    for col, (key, en, zh) in zip(st.columns(2), labs[i:i + 2]):
                        values[key] = col.number_input(tr(en, zh), 0.0, value=None,
                                                       step=0.1, format="%.3f", key=key)
            submitted = st.form_submit_button(tr("Calculate Risk", "计算风险"), type="primary",
                                              width="stretch", disabled=model is None)
            if submitted:
                if any(values[key] is None for key in required):
                    st.session_state.pop("risk_result", None)
                    st.error(tr("Complete all patient and pain fields.", "请填写所有患者信息和疼痛特征。"))
                else:
                    probabilities = {scope: predict_probability(fit, values) for scope, fit
                                     in fits_by_model[model].items() if fit is not None}
                    st.session_state["risk_result"] = (model, values, probabilities)
    with right:
        st.subheader(tr("Repeated rescue opioid use", "重复补救阿片镇痛"))
        st.caption(tr("At least two rescue opioid doses within each interval.",
                      "各时间窗内至少使用两次补救阿片镇痛。"))
        result = st.session_state.get("risk_result")
        probabilities = result[2] if result and (model, values) == result[:2] else {}
        for scope in ENDPOINTS:
            risk_card(scope, probabilities.get(scope), not fits_by_model.get(model, {}).get(scope))


def binary(label, key):
    return risk_select(label, [0, 1], key, lambda x: tr("Yes", "是") if x else tr("No", "否"))


def trajectory():
    heading(tr("Pain trajectory", "疼痛轨迹"),
            tr("Enter hours since admission for pain assessments and optional rescue opioid doses.",
               "输入每次疼痛评估距入院的小时数，并可填写补救阿片镇痛时间。"))
    left, right = st.columns([1, 1.48], gap="medium")
    with left, st.container(border=True, key="panel-trajectory-input"):
        st.subheader(tr("First 48 hours", "入院后首 48 小时"))
        editor_key = f"observations_{st.session_state.get('language')}"
        if editor_key not in st.session_state:
            blank = pd.DataFrame(index=range(4), columns=["hour", "nrs", "rescue"], dtype=float)
            st.session_state["trajectory_base"] = st.session_state.get("trajectory_values", blank)
        edited = st.data_editor(
            st.session_state["trajectory_base"], key=editor_key, hide_index=True, num_rows="dynamic",
            column_config={
                "hour": st.column_config.NumberColumn(tr("Time (h)", "评估时间（h）"), min_value=0, max_value=48),
                "nrs": st.column_config.NumberColumn(tr("NRS (0–10)", "NRS（0–10）"), min_value=0, max_value=10),
                "rescue": st.column_config.NumberColumn(tr("Rescue (h)", "补救镇痛（h）"), min_value=0, max_value=48),
            },
            width="stretch", height=230,
        )
        st.session_state["trajectory_values"] = edited
        incomplete = edited["hour"].isna() ^ edited["nrs"].isna()
        if incomplete.any():
            st.caption(tr("Rows need both an assessment time and score to count.",
                          "评估时间和评分均填写后，该条记录才计入特征。"))
        else:
            st.caption(tr("TWA uses the observed time span. Same-time scores are averaged for TWA, SD and MASD.",
                          "时间加权 NRS 使用实际观测跨度。同一时点的评分先取均值，再计算时间加权 NRS、标准差和 MASD。"))
        observations = edited[["hour", "nrs"]].dropna().sort_values("hour")
        raw = list(observations.itertuples(index=False, name=None))
        features, hours, scores = pain_features(raw)
        rescue = edited["rescue"].dropna().sort_values().tolist()
    with right, st.container(border=True, key="panel-trajectory-chart"):
        st.subheader(tr("Observed NRS", "实测 NRS"))
        fig = go.Figure()
        fig.add_hline(y=4, line_dash="dash", line_color="#768A9C", annotation_text="NRS = 4",
                      annotation_position="top right")
        fig.add_scatter(x=hours, y=scores, mode="lines", name=tr("Mean at each time", "同一时点评分均值"),
                        line=dict(color=BLUE, width=2.6))
        fig.add_scatter(x=observations["hour"], y=observations["nrs"], mode="markers",
                        name=tr("Pain assessment", "疼痛评估"),
                        marker=dict(size=9, color=BLUE, line=dict(color="white", width=1.4)))
        if rescue:
            for hour in rescue:
                fig.add_vline(x=hour, line_color="#D89051", line_dash="dot")
            fig.add_scatter(x=rescue, y=[9.7] * len(rescue), mode="markers",
                            name=tr("Rescue opioid", "补救阿片镇痛"),
                            hovertemplate="%{x:.2f} h<extra></extra>",
                            marker=dict(symbol="diamond", size=10, color="#B36039"))
        fig.update_xaxes(range=[0, 48], dtick=8)
        fig.update_yaxes(range=[0, 10], dtick=2)
        chart(fig, tr("Hours since admission", "入院后小时数"), "NRS", height=273)
    for col, (key, title) in zip(st.columns(5), FEATURES.items()):
        with col:
            value = features[key]
            metric(tr(*title), "—" if value is None or not raw else f"{value:.2f}" if key != "nge448" else str(value))

    cluster = load_parameters().get("cluster")
    stratum = classify_phenotype(features, cluster) if cluster else None
    rule = peak_stratum(features["peak48"])
    ranges = ("≤3", "3 < NRS ≤5", ">5")
    a, b = st.columns(2)
    with a:
        detail = (tr(("Lower peak", "Intermediate peak", "Higher peak")[stratum],
                     ("较低峰值", "中等峰值", "较高峰值")[stratum]) if stratum is not None else
            tr("Requires two distinct assessment times", "至少需要两个不同的评估时间")
            if cluster else tr("Cluster parameters unavailable", "聚类参数缺失"))
        metric(tr("K-means pain stratum", "K-means 疼痛分层"), f"P{stratum}" if stratum is not None else "—", detail)
    with b:
        metric(tr("Peak NRS rule", "峰值 NRS 规则"), ranges[rule] if rule is not None else "—")


def performance():
    heading(tr("Model performance", "模型性能"),
            tr("Temporal validation in the 2024–2026 48-hour landmark cohort.",
               "使用 2024–2026 年 48 小时界标队列进行时间验证。"))
    options = (DISCHARGE, FIXED)
    scope = st.segmented_control(tr("Outcome interval", "结局时间窗"), options, default=DISCHARGE,
                                 format_func=lambda key: tr(*ENDPOINTS[key]), key="validation_scope") or DISCHARGE
    metrics = table("validation").query("scope == @scope")
    reference = metrics.loc[metrics.Model == M3].iloc[0]
    a, b, c = st.columns(3)
    with a:
        metric("M3 AUROC", f"{reference.AUC:.3f}", f"95% CI {reference.AUC_lo:.3f}–{reference.AUC_hi:.3f}")
    with b:
        metric(tr("Temporal validation", "时间验证样本"), f"{reference.Val_N:,}", tr("Admissions", "住院病例"))
    with c:
        metric(tr("Observed event rate", "观察到的事件发生率"), f"{reference.prevalence:.1%}",
               tr(f"{reference.Val_Events} with repeated rescue", f"{reference.Val_Events} 例发生重复补救镇痛"))

    tabs = [tr("Discrimination", "区分度"), tr("Calibration", "校准"),
            tr("Decision curves", "决策曲线"), tr("Cumulative incidence", "累积发生率")]
    discrimination_tab, calibration_tab, decision_tab, incidence_tab = st.tabs(
        tabs, key="performance_tab", on_change="rerun")
    if discrimination_tab.open:
        with discrimination_tab:
            discrimination(scope, metrics)
    if calibration_tab.open:
        with calibration_tab:
            if scope == DISCHARGE:
                calibration()
            else:
                st.info(tr("Calibration curves are available for the hour-48-to-discharge outcome.",
                           "现有校准曲线对应入院 48 小时后至出院的结局。"))
    if decision_tab.open:
        with decision_tab:
            if scope == DISCHARGE:
                decision_curves()
            else:
                st.info(tr("Decision curves are available for the hour-48-to-discharge outcome.",
                           "现有决策曲线对应入院 48 小时后至出院的结局。"))
    if incidence_tab.open:
        with incidence_tab:
            incidence()


def discrimination(scope, metrics):
    choices = metrics["Model"].tolist()
    selected = st.multiselect(tr("Models shown in curves", "曲线显示模型"), choices,
                              default=[model for model in (M3, M6, M7) if model in choices],
                              format_func=short_model, key="discrimination_models")
    data = table("discrimination").query("scope == @scope")
    roc, pr = go.Figure(), go.Figure()
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color="#A2AFBB", dash="dot"))
    prevalence = metrics.iloc[0].prevalence
    pr.add_hline(y=prevalence, line_color="#A2AFBB", line_dash="dot")
    for i, model in enumerate(selected):
        points = data.loc[data.model == model]
        line = dict(color=PALETTE[i % len(PALETTE)], width=2.3)
        roc.add_scatter(x=points.fpr, y=points.tpr, name=short_model(model), mode="lines", line=line)
        positive = points.dropna(subset=["precision"])
        pr.add_scatter(x=positive.tpr, y=positive.precision, name=short_model(model), mode="lines+markers",
                       marker=dict(size=4), line=line)
    for fig in (roc, pr):
        fig.update_xaxes(range=[0, 1], tickformat=".0%")
        fig.update_yaxes(range=[0, 1.015], tickformat=".0%")
    a, b = st.columns(2)
    with a, st.container(border=True, key="panel-roc"):
        st.subheader("ROC")
        chart(roc, tr("False-positive rate", "假阳性率"), tr("Sensitivity", "敏感度"), height=270)
    with b, st.container(border=True, key="panel-pr"):
        st.subheader(tr("Precision–recall", "精确率–召回率"))
        chart(pr, tr("Recall", "召回率"), tr("Precision", "精确率"), height=270)
    st.caption(tr("Curves show grouped validation points. The table gives the original full-resolution AUROC and AP.",
                  "曲线显示分组后的验证坐标，表格为原始完整分辨率计算的 AUROC 和 AP。"))
    display = metrics[["Model", "AUC", "AUC_lo", "AUC_hi", "AP", "Brier"]]
    number = lambda label: st.column_config.NumberColumn(label, format="%.3f")
    st.dataframe(display, hide_index=True, width="stretch", column_config={
        "Model": tr("Model", "模型"), "AUC": number("AUROC"), "AUC_lo": number(tr("95% CI lower", "95% CI 下限")),
        "AUC_hi": number(tr("95% CI upper", "95% CI 上限")), "AP": number("AP"), "Brier": number("Brier"),
    })


def short_model(model):
    if model == "M6_noDD":
        return tr("M6 without D-dimer", "M6 无 D-二聚体")
    return model.split("_")[0]


def calibration():
    data = table("calibration")
    with st.container(border=True, key="panel-calibration"):
        st.subheader(tr("Observed and predicted risk", "观察风险与预测风险"))
        fig = go.Figure()
        limit = max(data.hi.max(), data.pred.max()) * 1.08
        fig.add_scatter(x=[0, limit], y=[0, limit], mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color="#A2AFBB", dash="dot"))
        for i, (model, points) in enumerate(data.groupby("Model")):
            fig.add_scatter(x=points.pred, y=points.obs, mode="lines+markers", name=short_model(model),
                            line=dict(color=PALETTE[i], width=2.2),
                            error_y=dict(array=points.hi - points.obs, arrayminus=points.obs - points.lo,
                                         symmetric=False, thickness=1.3))
        fig.update_xaxes(tickformat=".0%", range=[0, limit])
        fig.update_yaxes(tickformat=".0%", range=[0, limit])
        chart(fig, tr("Mean predicted probability", "平均预测概率"), tr("Observed proportion", "观察比例"))


def decision_curves():
    data = table("decision_curve")
    with st.container(border=True, key="panel-decision-curve"):
        st.subheader(tr("Net benefit by threshold", "各阈值的净获益"))
        fig = go.Figure()
        defaults = {"Assess all": tr("Assess all", "评估所有人"), "Assess none": tr("Assess none", "均不评估")}
        groups = data.groupby("model", sort=False)
        for i, (model, points) in enumerate(groups):
            fig.add_scatter(x=points.threshold, y=points.net_benefit, mode="lines",
                            name=defaults.get(model, short_model(model)),
                            line=dict(color="#8A99A6" if model in defaults else PALETTE[(i - 2) % len(PALETTE)],
                                      dash="dash" if model in defaults else "solid", width=2))
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(range=[-0.035, 0.1])
        chart(fig, tr("Risk threshold", "风险阈值"), tr("Net benefit", "净获益"))


def incidence():
    data = table("incidence")
    with st.container(border=True, key="panel-incidence"):
        st.subheader(tr("Repeated rescue opioid use by pain stratum", "各疼痛分层的重复补救阿片镇痛"))
        st.caption(tr("Pooled landmark cohort, with discharge as a competing event.",
                      "合并界标队列，以出院为竞争事件。"))
        fig = go.Figure()
        for i, (stratum, points) in enumerate(data.groupby("Stratum")):
            fig.add_scatter(x=points.days_post48, y=points.CIF, mode="lines+markers", name=stratum,
                            line=dict(color=(BLUE, TEAL, "#B36039")[i], width=2.5),
                            error_y=dict(array=points.CI_hi - points.CIF,
                                         arrayminus=points.CIF - points.CI_lo,
                                         symmetric=False, thickness=1.3))
        fig.update_xaxes(tickmode="array", tickvals=[1, 3, 5, 7])
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        chart(fig, tr("Days after hour 48", "48 小时界标后天数"), tr("Cumulative incidence", "累积发生率"))


st.set_page_config(page_title="HZ-Pain Navigator", layout="wide", initial_sidebar_state="collapsed")
st.html(ASSETS / "dashboard.css")
st.session_state.setdefault("language", "English")
calculator_page = st.Page(calculator, title=tr("Risk Calculator", "风险预测"), url_path="risk-calculator")
trajectory_page = st.Page(trajectory, title=tr("Pain Trajectory", "疼痛轨迹"), url_path="pain-trajectory")
performance_page = st.Page(performance, title=tr("Model Performance", "模型性能"), url_path="model-performance")
home_page = st.Page(lambda: home(calculator_page), title=tr("Home", "首页"), default=True)
pages = [home_page, calculator_page, trajectory_page, performance_page]
page = st.navigation(pages, position="hidden")

with st.container(key="topbar"):
    brand, *nav, locale = st.columns([2.25, 0.7, 1.32, 1.25, 1.55, 1.04], vertical_alignment="center", gap="small")
    with brand:
        st.html('<div class="brand"><span aria-hidden="true">+</span>HZ-Pain Navigator</div>')
    for col, link in zip(nav, pages):
        col.page_link(link)
    locale.selectbox(tr("Language", "语言"), ["English", "中文"], key="language", label_visibility="collapsed")

page.run()
st.html(f'<footer class="disclaimer">{DISCLAIMER}</footer>')
