"""
Hospital Analytics app (Streamlit)

Run on your computer:   streamlit run app.py
Deploy for free:        push this folder to GitHub, then create the app on share.streamlit.io (see README.md)
"""
import numpy as np
import pandas as pd
import streamlit as st

import hospital_core as hc

st.set_page_config(page_title="Hospital Analytics", page_icon="🏥", layout="wide")


# ------------------------------------------------------------------
# Cached loaders: each runs once per seed, then the result is reused
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Creating hospital data…")
def load_data(seed):
    return hc.generate_hospital_data(seed)


@st.cache_resource(show_spinner="Training prediction models (first time only, about 10 seconds)…")
def load_models(seed):
    admissions, _, _ = load_data(seed)
    readmit = hc.train_readmission(admissions, seed)
    los = hc.train_los(admissions, readmit["split_date"], seed)
    return readmit, los


@st.cache_resource(show_spinner="Measuring which features matter…")
def load_importance(seed):
    return hc.importance_fig(load_models(seed)[0], seed)


@st.cache_data(show_spinner="Forecasting…")
def load_forecast(seed, horizon, target):
    admissions, _, census = load_data(seed)
    return hc.run_forecast(admissions, census, horizon, target)


@st.cache_data(show_spinner=False)
def run_simulation(params):
    return hc.simulate_ed(**dict(params))


@st.cache_data(show_spinner="Running the simulation many times…")
def run_sweeps(params):
    base = dict(params)
    n_doc = base["n_doctors"]
    exp_census = base["arrivals_per_day"] * (hc.TRIAGE.share * hc.TRIAGE.p_admit).sum() * base["mean_stay_days"]
    step = max(1, round(exp_census * 0.05))
    beds = range(max(10, int(exp_census * 0.85)), int(exp_census * 1.45) + 1, step)
    doc_sweep = hc.scenario_sweep("n_doctors", range(max(1, n_doc - 3), n_doc + 5), base)
    bed_sweep = hc.scenario_sweep("n_beds", beds, base)
    return doc_sweep, bed_sweep


# ------------------------------------------------------------------
# Small display helpers
# ------------------------------------------------------------------
def show_metrics(cards, cols=4):
    """KPI cards. Arrows show direction; 'inverse' colouring means lower is better."""
    for i in range(0, len(cards), cols):
        row = st.columns(cols)
        for card, col in zip(cards[i:i + cols], row):
            d = card.get("delta")
            delta = None if d is None or (isinstance(d, float) and np.isnan(d)) else f"{d:+.1f}{card.get('delta_unit', '%')}"
            color = {"up": "normal", "down": "inverse"}.get(card.get("good_when"), "off")
            col.metric(card["label"], card["value"], delta=delta, delta_color=color, help=card.get("note"), border=True)


def chart(fig, key):
    st.plotly_chart(fig, theme=None, key=key)


def table(df, money=(), pct=(), dec=(), formats=None, status_col=None):
    fmt = {c: hc.fmt_inr for c in money}
    fmt.update({c: "{:.1f}%" for c in pct})
    fmt.update({c: "{:.2f}" for c in dec})
    fmt.update(formats or {})
    names = {c: c.replace("_pct", " (%)").replace("_", " ").capitalize() if ("_" in c or c.islower()) else c
             for c in df.columns}
    sty = df.rename(columns=names).style.format({names[c]: f for c, f in fmt.items() if c in names})
    if status_col:
        def _color(v):
            v = str(v)
            c = hc.STATUS["critical"] if v.startswith("✗") else ("#9a6700" if v.startswith("!") else hc.GOOD_TEXT)
            return f"color:{c};font-weight:600"
        sty = sty.map(_color, subset=[names[status_col]])
    st.dataframe(sty, hide_index=True)


# ------------------------------------------------------------------
# Sidebar: navigation and settings
# ------------------------------------------------------------------
st.sidebar.title("🏥 Hospital Analytics")
page = st.sidebar.radio("Go to", ["📊 Dashboard", "🛏️ Front desk", "🚑 ED simulation",
                                  "🤖 Predictions", "📈 Forecast"])
seed = int(st.sidebar.number_input("Random seed (change it for a different hospital)", 1, 9999, 42))
admissions, doctors, census = load_data(seed)
st.sidebar.download_button("⬇️ Download admissions (CSV)", admissions.to_csv(index=False).encode("utf-8"),
                           file_name="admissions.csv", mime="text/csv")
st.sidebar.caption(f"{hc.HOSPITAL_NAME} is fictional. All {len(admissions):,} admissions are randomly generated "
                   f"({hc.DATA_START} to {hc.DATA_END}).")


# ==================================================================
# 📊 DASHBOARD
# ==================================================================
if page == "📊 Dashboard":
    st.title("Executive dashboard")
    c1, c2, _ = st.columns([2, 2, 3])
    dept = c1.selectbox("Department", [hc.ALL] + hc.DEPT_NAMES)
    period_names = {30: "Last 30 days", 90: "Last 90 days", 365: "Last 12 months", 0: "All time (24 months)"}
    days = c2.selectbox("Period", list(period_names), index=1, format_func=period_names.get)

    A, cen, beds, start, cards = hc.dashboard_kpis(admissions, census, dept, days)
    st.caption(f"{start:%d %b %Y} – {hc.TODAY:%d %b %Y}"
               + ("" if not days else f" · arrows compare with the previous {days} days"))
    show_metrics(cards)

    t1, t2, t3, t4, t5 = st.tabs(["Trends", "By department", "Patients", "Finance", "Top diagnoses"])
    with t1:
        chart(hc.fig_trends(A, cen, beds, start), "trends")
    with t2:
        fig, _ = hc.fig_breakdown(A, start, dept)
        chart(fig, "breakdown")
    with t3:
        chart(hc.fig_patients(A, start), "patients")
    with t4:
        chart(hc.fig_finance(A, start, days or None, dept), "finance")
    with t5:
        table(hc.top_diagnoses(A, start), money=("avg_bill", "revenue"), pct=("readmission_pct", "mortality_pct"),
              dec=("avg_stay_days",))


# ==================================================================
# 🛏️ FRONT DESK (Hospital Management System)
# ==================================================================
elif page == "🛏️ Front desk":
    st.title("Front desk · Hospital Management System")
    if st.session_state.get("hms_seed") != seed:
        current = admissions[admissions.status == "Admitted"]
        st.session_state.hms = hc.HospitalManagementSystem(hc.HOSPITAL_NAME, doctors, hc.DEPT_BEDS, current,
                                                           hc.DATA_END, np.random.default_rng(seed))
        st.session_state.hms_seed = seed
    hms = st.session_state.hms
    st.caption("Changes are kept while this browser tab is open. Reloading the page starts again from the data.")

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("New patient")
        name = st.text_input("Name", "Kiran Joshi")
        a1, a2 = st.columns(2)
        age = a1.number_input("Age", 0, 110, 58)
        gender = a2.selectbox("Gender", ["Female", "Male", "Other"], index=1)
        payer = st.selectbox("Payment", hc.PAYERS, index=1)
        dept = st.selectbox("Department", hc.DEPT_NAMES, index=1)
        diag = st.selectbox("Diagnosis (for admission)", [d[0] for d in hc.DIAGNOSES[dept]])
        sev = st.select_slider("Severity", options=[1, 2, 3, 4], value=2, format_func=lambda k: hc.SEVERITY_LABELS[k])
        b1, b2 = st.columns(2)
        if b1.button("Register + book OPD", type="primary"):
            p = hms.register_patient(name, age, gender, "", payer)
            a = hms.book_appointment(p.patient_id, dept)
            st.success(f"**{p.name}** ({p.patient_id}) is booked with **{a['doctor']}**, {a['department']}, "
                       f"on **{a['date']:%a %d %b} at {a['time']}** · appointment {a['appointment_id']}")
        if b2.button("Register + admit"):
            p = hms.register_patient(name, age, gender, "", payer)
            a = hms.admit_patient(p.patient_id, dept, diag, sev)
            if a["bed"]:
                st.success(f"**{p.name}** ({p.patient_id}) admitted to {dept} · **bed {a['bed']}** · admission {a['admission_id']}")
            else:
                st.warning(f"No free bed in {dept}. **{p.name}** is number {len(hms.waitlist[dept])} on the waiting list.")
    with right:
        chart(hms.bed_board(), "bedboard")

    tab1, tab2, tab3 = st.tabs(["Discharge a patient", "Bed status", "OPD appointments booked here"])
    with tab1:
        in_bed = [a for a in hms.admissions.values() if a["bed"]]
        in_bed.sort(key=lambda a: (not a["admission_id"].startswith("NA"), a["department"], a["bed"]))
        labels = {a["admission_id"]: f"{a['admission_id']} · {a['department']} · bed {a['bed']} · {a['diagnosis']}" for a in in_bed}
        choice = st.selectbox("Patient to discharge (new admissions first)", list(labels), format_func=labels.get)
        if choice and st.button("Discharge and make bill", type="primary"):
            patient = hms.patients.get(hms.admissions[choice]["patient_id"])
            bill, moved = hms.discharge_patient(choice)
            st.markdown(f"**Discharge bill** · {patient.name if patient else choice} · {patient.insurance if patient else ''}")
            st.dataframe(bill, hide_index=True)
            if moved:
                st.info(f"The bed was given to the next waiting patient ({moved}).")
    with tab2:
        table(hms.bed_status(), pct=("occupancy_pct",))
    with tab3:
        appts = hms.appointments_table()
        if len(appts):
            appts = appts.assign(date=appts.date.dt.strftime("%a %d %b"))
            st.dataframe(appts[["appointment_id", "patient_id", "doctor", "department", "date", "time", "status"]],
                         hide_index=True)
        else:
            st.info("No appointments booked yet. Use **Register + book OPD**.")


# ==================================================================
# 🚑 EMERGENCY DEPARTMENT SIMULATION
# ==================================================================
elif page == "🚑 ED simulation":
    st.title("Emergency Department simulation")
    st.caption("Every patient is followed minute by minute: arrive → triage → wait for a doctor (most urgent first) → "
               "consultation → tests → go home, or wait for a ward bed. Move a slider and the simulation runs again.")
    c1, c2, c3 = st.columns(3)
    params = dict(
        arrivals_per_day=c1.slider("Arrivals per day", 60, 300, 140, 10),
        n_doctors=c2.slider("Doctors on duty", 1, 12, 5),
        n_nurses=c3.slider("Triage nurses", 1, 6, 2),
        n_beds=c1.slider("Ward beds for ED admissions", 40, 250, 110, 5),
        mean_stay_days=c2.slider("Average ward stay (days)", 1.0, 7.0, 2.5, 0.5),
        days=c3.slider("Days to simulate", 7, 60, 30),
    )
    key = tuple(sorted(params.items()))
    cards, figs = hc.sim_results(run_simulation(key))
    show_metrics(cards)
    t1, t2, t3 = st.tabs(["Crowding", "Waiting by urgency", "Peak hours"])
    for tab, fig, k in zip((t1, t2, t3), figs, ("crowd", "urgency", "hours")):
        with tab:
            chart(fig, k)

    st.subheader("What-if: how many doctors and beds are enough?")
    st.caption("Runs the simulation 3 times for each option around your current settings, and finds the smallest "
               "number that meets the targets.")
    if st.button("Run what-if analysis", type="primary") or st.session_state.get("sweep_key") == key:
        st.session_state.sweep_key = key
        doc_sweep, bed_sweep = run_sweeps(key)
        rec_doc = hc.recommend(doc_sweep, "n_doctors", lambda d: (d.avg_wait <= 30) & (d.lwbs <= 2))
        rec_bed = hc.recommend(bed_sweep, "n_beds", lambda d: (d.avg_boarding_h <= 1) & (d.within_4h >= 95))
        m1, m2 = st.columns(2)
        m1.metric("Recommended doctors on duty", rec_doc or f"more than {doc_sweep.n_doctors.max()}", border=True,
                  help="Smallest number with an average wait of 30 min or less and 2% or fewer leaving unseen")
        m2.metric("Recommended ward beds for ED admissions", rec_bed or f"more than {bed_sweep.n_beds.max()}", border=True,
                  help="Smallest number with a bed wait of 1 hour or less and 95% or more finished within 4 hours")
        chart(hc.sweep_fig(doc_sweep, "n_doctors", "Doctors",
                           [("avg_wait", "Average wait for a doctor (min)", 30), ("lwbs", "Left without being seen (%)", 2),
                            ("doctor_util", "Doctor utilisation (%)", None)], rec_doc, "How many ED doctors?"), "sweep_doc")
        chart(hc.sweep_fig(bed_sweep, "n_beds", "Ward beds",
                           [("avg_boarding_h", "Average wait for a ward bed (hours)", 1),
                            ("within_4h", "Finished in ED within 4 hours (%)", 95),
                            ("bed_occ", "Ward bed occupancy (%)", None)], rec_bed, "How many ward beds?"), "sweep_bed")


# ==================================================================
# 🤖 PREDICTIONS (machine learning)
# ==================================================================
elif page == "🤖 Predictions":
    st.title("Machine-learning predictions")
    readmit, los = load_models(seed)
    t1, t2, t3 = st.tabs(["Patient risk calculator", "Readmission model", "Length-of-stay model"])

    with t1:
        st.caption(f"Enter the patient's details. Model: {readmit['best']}. Results update as you type.")
        c1, c2, c3 = st.columns(3)
        dept = c1.selectbox("Department", hc.DEPT_NAMES, index=1, key="rc_dept")
        v = dict(
            department=dept,
            diagnosis=c1.selectbox("Diagnosis", [d[0] for d in hc.DIAGNOSES[dept]], key="rc_diag"),
            admission_type=c1.selectbox("Admission type", ["Emergency", "Elective", "OPD referral"]),
            age=c2.slider("Age", 0, 100, 68),
            gender=c2.selectbox("Gender", ["Female", "Male"], index=1, key="rc_gender"),
            severity=c2.select_slider("Severity", [1, 2, 3, 4], value=3, format_func=lambda k: hc.SEVERITY_LABELS[k],
                                      key="rc_sev"),
            comorbidities=c3.slider("Other illnesses", 0, 6, 3),
            prior_admissions_12m=c3.slider("Admissions in the last 12 months", 0, 8, 2),
            insurance=c3.selectbox("Payment", hc.PAYERS, index=3, key="rc_pay"),
            discharge_disposition=c1.selectbox("Leaves hospital to", ["Home", "Transferred", "Left against advice"]),
            icu_stay=c2.checkbox("Needed ICU", True),
        )
        out = hc.predict_patient(readmit, los, v)
        icon = {"High": "🔴 ✗ High", "Medium": "🟡 ! Medium", "Low": "🟢 ✓ Low"}[out["tier"]]
        show_metrics([
            dict(label="Predicted length of stay", value=f"{out['stay']:.1f} days",
                 note=f"Department average: {los['dept_avg'][dept]:.1f} days"),
            dict(label="30-day readmission risk", value=f"{out['risk']:.1f}%",
                 note=f"Hospital average: {readmit['base_rate']:.1f}%"),
            dict(label="Risk tier", value=icon, note="Low < 10% · Medium 10–20% · High ≥ 20%"),
            dict(label="Risk if a follow-up visit is booked", value=f"{out['risk_followup']:.1f}%",
                 note="Only applies when the patient goes home"),
        ])
        if out["tips"]:
            st.markdown("**Suggested actions**\n" + "\n".join(f"- {t}" for t in out["tips"]))

    with t2:
        st.caption(f"Trained on {readmit['n_train']:,} discharges up to {readmit['split_date']:%d %b %Y}, tested on "
                   f"{len(readmit['test']):,} later discharges the models never saw.")
        table(readmit["results"].rename(columns={
            "roc_auc": "ROC AUC", "pr_auc": "PR AUC", "brier": "Brier score (lower = better)",
            "caught_pct": "% of readmissions caught in top-20% risk", "precision_pct": "% of flagged who were readmitted"}),
            pct=("% of readmissions caught in top-20% risk", "% of flagged who were readmitted"),
            formats={"ROC AUC": "{:.3f}", "PR AUC": "{:.3f}", "Brier score (lower = better)": "{:.4f}"})
        chart(hc.readmission_fig(readmit), "roc")
        chart(load_importance(seed), "importance")

    with t3:
        show_metrics([
            dict(label="Average error · ML model", value=f"{los['mae_model']:.2f} days", note="Mean absolute error"),
            dict(label="Average error · rule of thumb", value=f"{los['mae_base']:.2f} days", note="Usual stay for the diagnosis"),
            dict(label="Improvement", value=f"{100 * (1 - los['mae_model'] / los['mae_base']):.0f}%",
                 note="Smaller error than the rule of thumb"),
            dict(label="R² (variance explained)", value=f"{los['r2']:.2f}", note="1.0 would be perfect"),
        ])
        chart(hc.los_fig(los), "los")


# ==================================================================
# 📈 FORECAST
# ==================================================================
elif page == "📈 Forecast":
    st.title("Demand forecast · admissions → beds → nurses")
    c1, c2, _ = st.columns([2, 2, 3])
    horizon = c1.select_slider("Days to forecast", [30, 45, 60, 75, 90], value=60)
    target = c2.slider("Safe occupancy limit", 0.75, 0.95, 0.85, 0.05, format="%.2f")
    f = load_forecast(seed, horizon, target)
    bt, ct = f["bt"], f["cen_total"]
    st.caption(f"{f['future_idx'][0]:%d %b %Y} – {f['future_idx'][-1]:%d %b %Y} · Poisson regression with weekday, "
               "season and trend, converted to beds with each department's real length-of-stay pattern")
    show_metrics([
        dict(label="Expected admissions · next 30 days", value=f"{f['fc'].iloc[:30].sum():,.0f}",
             delta=hc.pct_change(f["fc"].iloc[:30].sum(), f["last_year"]), good_when=None,
             note="Arrow compares with the same 30 days last year"),
        dict(label="Busiest forecast day", value=f"{f['fc'].max():.0f} admissions", note=f"{f['fc'].idxmax():%a %d %b %Y}"),
        dict(label="Peak bed census", value=f"{ct.max():.0f} / {hc.TOTAL_BEDS}",
             note=f"{100 * ct.max() / hc.TOTAL_BEDS:.0f}% occupancy on {f['peak_day']:%d %b}"),
        dict(label=f"Days above {target:.0%} occupancy", value=f"{int((ct / hc.TOTAL_BEDS > target).sum())} of {horizon}"),
        dict(label="Nurses per shift on the peak day", value=f"{f['nurses_peak']}", note="From ward nurse-to-patient ratios"),
        dict(label="Backtest error · model", value=f"{bt['model_mape']:.1f}%", note=f"MAE {bt['model_mae']:.1f} admissions/day"),
        dict(label="Backtest error · same day last week", value=f"{bt['naive_mape']:.1f}%",
             note=f"MAE {bt['naive_mae']:.1f} admissions/day"),
        dict(label="Model improvement", value=f"{100 * (1 - bt['model_mae'] / bt['naive_mae']):.0f}%",
             note="Smaller error than the simple rule"),
    ])
    f1, f2, f3 = hc.forecast_figs(f, census)
    t1, t2, t3 = st.tabs(["Admissions", "Beds", "Backtest"])
    with t1:
        chart(f1, "fc_adm")
    with t2:
        chart(f3, "fc_beds")
    with t3:
        chart(f2, "fc_bt")
    st.subheader("Department plan · next 30 days")
    st.caption(f"Busy day = 9 days in 10 are quieter. Beds are sized for {target:.0%} occupancy.")
    table(f["plan"], pct=("busy_day_occupancy_pct",), dec=("avg_beds_occupied", "busy_day_beds_occupied"),
          formats={"expected_admissions": "{:,.0f}"}, status_col="status")
