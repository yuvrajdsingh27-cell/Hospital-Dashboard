"""
hospital_core.py: all the hospital logic, with no Streamlit code.

  * synthetic data for a fictional hospital (admissions, doctors, bed census)
  * Hospital Management System (patients, OPD appointments, beds, bills)
  * dashboard charts
  * Emergency Department discrete-event simulation
  * ML models: 30-day readmission risk and length of stay
  * demand forecast: admissions -> beds -> nurses

app.py imports this file and builds the web pages.
"""
import math, heapq, itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, brier_score_loss,
                             mean_absolute_error, r2_score)
from sklearn.inspection import permutation_importance

# ---------------- Settings you can change ----------------
HOSPITAL_NAME = "Demo Multi-Speciality Hospital"   # fictional
CURRENCY = "₹"
DATA_START = "2024-12-01"
DATA_END = "2026-11-30"          # "today" in this app
TOTAL_BEDS = 300
TODAY = pd.Timestamp(DATA_END)


# ============================================================
# Look & formatting
# ============================================================
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = PALETTE[0], PALETTE[1]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9c9c9"
GOOD_TEXT, BAD_TEXT = "#006c10", "#dc3c3d"
BLUE_SCALE = [[0.0, "#cce3fd"], [0.25, "#84b9f3"], [0.5, "#338ced"], [0.75, "#1b64be"], [1.0, "#0e3d7e"]]
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
PAYER_COLORS = {"Govt scheme": PALETTE[0], "Private insurance": PALETTE[1],
                "Corporate": PALETTE[2], "Self-pay": PALETTE[3]}

pio.templates["hospital"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=13, color=INK),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    colorway=PALETTE,
    title=dict(x=0.01, xanchor="left", y=0.975, yanchor="top", font=dict(size=17, color=INK)),
    xaxis=dict(showgrid=False, showline=True, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
               tickfont=dict(color=INK2), title=dict(font=dict(color=INK2)), zeroline=False),
    yaxis=dict(showgrid=True, gridcolor=GRID, gridwidth=1, showline=False,
               tickfont=dict(color=INK2), title=dict(font=dict(color=INK2)), zeroline=False),
    # legend sits top-right, level with the title, so it never collides with subplot titles
    legend=dict(orientation="h", yref="container", y=0.975, yanchor="top", xanchor="right", x=1,
                font=dict(color=INK2, size=12)),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRID, font=dict(family=FONT, color=INK)),
    margin=dict(l=60, r=30, t=95, b=50),
    bargap=0.3, barcornerradius=4,
))
pio.templates.default = "hospital"


def tidy(fig):
    """Smaller, grey subplot titles so the chart title stays the headline."""
    fig.update_annotations(font=dict(size=13, color=INK2))
    return fig


def fmt_money(x):
    """Short Indian style for headline numbers: ₹ Cr (crore = 1,00,00,000) and ₹ L (lakh = 1,00,000)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    sign, x = ("−" if x < 0 else ""), abs(x)
    if x >= 1e7:
        return f"{sign}{CURRENCY}{x/1e7:,.2f} Cr"
    if x >= 1e5:
        return f"{sign}{CURRENCY}{x/1e5:,.1f} L"
    return f"{sign}{CURRENCY}{x:,.0f}"


def fmt_inr(x):
    """Exact rupees with Indian digit grouping, e.g. ₹12,34,567 (used in tables and bills)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    sign, digits = ("−" if x < 0 else ""), str(int(round(abs(x))))
    if len(digits) > 3:
        head, groups = digits[:-3], []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        digits = ",".join(([head] if head else []) + groups) + "," + digits[-3:]
    return f"{sign}{CURRENCY}{digits}"


def pct_change(new, old):
    if old is None or new is None or old == 0 or np.isnan(old) or np.isnan(new):
        return None
    return (new - old) / abs(old) * 100


# ============================================================
# 1. Synthetic data
# ============================================================
DEPT = pd.DataFrame([
    ("General Medicine",          0.22, 69, 3.2, 4500,  0.35, 0.55, 0.10),
    ("Cardiology",                0.12, 47, 4.0, 9000,  0.0, 0.60, 0.20),
    ("Orthopaedics",              0.11, 35, 4.0, 7000, -0.1, 0.35, 0.45),
    ("Paediatrics",               0.13, 29, 2.4, 4000,  0.30, 0.50, 0.05),
    ("Obstetrics & Gynaecology",  0.14, 29, 2.5, 5000,  0.0, 0.30, 0.40),
    ("Neurology",                 0.08, 36, 4.6, 8500,  0.0, 0.55, 0.15),
    ("Oncology",                  0.08, 23, 3.6, 10000, 0.0, 0.10, 0.70),
    ("General Surgery",           0.12, 32, 3.2, 7500,  0.0, 0.45, 0.35),
], columns=["department", "share", "beds", "base_los", "room_rate", "monsoon_sens", "p_emergency", "p_elective"])
assert DEPT.beds.sum() == TOTAL_BEDS
DEPT_NAMES = DEPT.department.tolist()
DEPT_BEDS = dict(zip(DEPT.department, DEPT.beds))

DIAGNOSES = {
    "General Medicine": [("Dengue fever", .14, 0, 4.0), ("Malaria", .08, 0, 3.0), ("Typhoid", .10, 0, 1.5),
                         ("Pneumonia", .20, 0, 0.0), ("Diabetes complications", .26, 0, 0.0),
                         ("Urinary tract infection", .22, 0, 0.0)],
    "Cardiology": [("Heart attack (MI)", .25, 150000, 0), ("Heart failure", .30, 0, 0),
                   ("Arrhythmia", .20, 25000, 0), ("Unstable angina", .25, 60000, 0)],
    "Orthopaedics": [("Hip fracture", .22, 120000, 0), ("Knee replacement", .23, 180000, 0),
                     ("Limb fracture", .35, 45000, 0), ("Spine disorder", .20, 90000, 0)],
    "Paediatrics": [("Bronchiolitis", .22, 0, 0.5), ("Gastroenteritis", .28, 0, 2.0),
                    ("Viral fever", .30, 0, 3.0), ("Childhood asthma", .20, 0, 0.0)],
    "Obstetrics & Gynaecology": [("Normal delivery", .45, 8000, 0), ("C-section delivery", .33, 35000, 0),
                                 ("High-risk pregnancy", .12, 0, 0), ("Hysterectomy", .10, 45000, 0)],
    "Neurology": [("Stroke", .40, 30000, 0), ("Epilepsy", .25, 0, 0),
                  ("Severe migraine", .15, 0, 0), ("Parkinson's disease", .20, 0, 0)],
    "Oncology": [("Chemotherapy cycle", .45, 30000, 0), ("Breast cancer", .20, 80000, 0),
                 ("Lung cancer", .20, 60000, 0), ("Leukaemia", .15, 50000, 0)],
    "General Surgery": [("Appendicitis", .30, 40000, 0), ("Hernia repair", .25, 45000, 0),
                        ("Gallbladder removal", .30, 55000, 0), ("Trauma surgery", .15, 70000, 0)],
}
SEVERITY_LABELS = {1: "Mild", 2: "Moderate", 3: "Severe", 4: "Critical"}
PAYERS = ["Govt scheme", "Private insurance", "Corporate", "Self-pay"]
COVERAGE = {"Govt scheme": 0.95, "Private insurance": 0.85, "Corporate": 0.90, "Self-pay": 0.0}


def pick(prob_matrix, rng):
    """Vectorised categorical draw: one choice per row of a probability matrix."""
    cum = np.cumsum(prob_matrix, axis=1)
    cum = cum / cum[:, -1:]
    u = rng.random(len(prob_matrix))[:, None]
    return np.minimum((u > cum).sum(axis=1), prob_matrix.shape[1] - 1)


def seasonality(dates):
    doy = dates.dayofyear.values
    monsoon = np.exp(-((doy - 228) / 32) ** 2)                    # peaks mid-August (dengue/malaria season)
    d_jan = np.minimum(np.abs(doy - 15), 365 - np.abs(doy - 15))
    winter = np.exp(-(d_jan / 25) ** 2)                            # mid-January respiratory bump
    return monsoon, winter


def generate_hospital_data(seed=42):
    """Returns (admissions, doctors, census). Same seed = same hospital."""
    rng = np.random.default_rng(seed)
    burn_in = 45   # extra days before DATA_START so the ward is already full on day 1
    dates = pd.date_range(pd.Timestamp(DATA_START) - pd.Timedelta(days=burn_in), DATA_END, freq="D")
    t_years = (dates - pd.Timestamp(DATA_START)).days.values / 365.25
    monsoon, winter = seasonality(dates)
    dow = np.array([1.12, 1.06, 1.02, 1.00, 0.98, 0.86, 0.78])[dates.dayofweek.values]
    lam = 47 * (1 + 0.07 * t_years) * dow * (1 + 0.15 * monsoon + 0.08 * winter)
    counts = rng.poisson(lam)

    n = counts.sum()
    day_idx = np.repeat(np.arange(len(dates)), counts)
    admit = dates[day_idx]
    m = monsoon[day_idx]
    load = (counts / lam)[day_idx]          # how busy that day was vs normal

    # --- department (more medicine/paediatrics in monsoon) ---
    W = DEPT.share.values[None, :] * (1 + DEPT.monsoon_sens.values[None, :] * m[:, None])
    d_i = pick(W, rng)
    dept = DEPT.department.values[d_i]
    D = DEPT.iloc[d_i].reset_index(drop=True)

    # --- age & gender ---
    age_params = {"General Medicine": (52, 18, 15, 95), "Cardiology": (61, 12, 25, 95),
                  "Orthopaedics": (47, 20, 8, 95), "Paediatrics": None,
                  "Obstetrics & Gynaecology": (29, 6, 18, 55), "Neurology": (55, 17, 15, 95),
                  "Oncology": (56, 13, 18, 90), "General Surgery": (42, 17, 15, 90)}
    age = np.zeros(n)
    for name, p in age_params.items():
        mask = dept == name
        if p is None:
            age[mask] = np.clip(rng.gamma(2.0, 2.4, mask.sum()), 0, 14)
        else:
            age[mask] = np.clip(rng.normal(p[0], p[1], mask.sum()), p[2], p[3])
    age = np.round(age).astype(int)
    p_male = np.where(dept == "Cardiology", 0.62, np.where(dept == "Paediatrics", 0.55, 0.53))
    gender = np.where(rng.random(n) < p_male, "Male", "Female")
    gender[dept == "Obstetrics & Gynaecology"] = "Female"

    # --- admission type & severity ---
    P_type = np.column_stack([D.p_emergency, D.p_elective, 1 - D.p_emergency - D.p_elective])
    adm_type = np.array(["Emergency", "Elective", "OPD referral"])[pick(P_type, rng)]
    sev_p = {"Emergency": [.15, .35, .33, .17], "Elective": [.45, .42, .11, .02], "OPD referral": [.30, .45, .20, .05]}
    P_sev = np.array([sev_p[t] for t in adm_type])
    severity = pick(P_sev, rng) + 1
    bump = (age >= 70) & (rng.random(n) < 0.15)
    severity = np.minimum(severity + bump, 4)

    # --- clinical history ---
    comorb = np.minimum(rng.poisson(0.2 + np.maximum(age - 30, 0) / 22), 6)
    prior = np.minimum(rng.poisson(0.15 + 0.18 * comorb + 1.2 * (dept == "Oncology") + 0.2 * (severity >= 3)), 8)
    p_icu = np.array([0.02, 0.06, 0.22, 0.60])[severity - 1] * np.where(np.isin(dept, ["Cardiology", "Neurology"]), 1.4, 1.0)
    icu = rng.random(n) < np.minimum(p_icu, 0.95)

    # --- diagnosis (dengue/malaria/viral fever rise in monsoon) ---
    diagnosis = np.empty(n, dtype=object)
    proc_cost = np.zeros(n)
    for name, items in DIAGNOSES.items():
        mask = np.where(dept == name)[0]
        w = np.array([it[1] for it in items])[None, :] * (1 + np.array([it[3] for it in items])[None, :] * m[mask, None])
        k = pick(w, rng)
        diagnosis[mask] = np.array([it[0] for it in items], dtype=object)[k]
        proc_cost[mask] = np.array([it[2] for it in items])[k]

    # --- length of stay ---
    sev_mult = np.array([0.6, 0.9, 1.35, 2.0])[severity - 1]
    mean_los = D.base_los.values * sev_mult * (1 + 0.06 * comorb) * (1 + 0.005 * np.maximum(age - 50, 0)) * np.where(icu, 1.35, 1.0)
    los = np.clip(np.ceil(rng.gamma(2.2, mean_los / 2.2)), 1, 45).astype(int)
    discharge = admit + pd.to_timedelta(los, unit="D")

    # --- payer, disposition, follow-up ---
    payer = np.array(PAYERS)[pick(np.tile([0.32, 0.28, 0.07, 0.33], (n, 1)), rng)]
    p_died = np.array([0.001, 0.004, 0.02, 0.09])[severity - 1] * (1 + np.maximum(age - 60, 0) / 30) * np.where(icu, 1.5, 1.0)
    p_lama = np.where(payer == "Self-pay", 0.04, 0.02)
    u = rng.random(n)
    disposition = np.where(u < p_died, "Died",
                  np.where(u < p_died + p_lama, "Left against advice",
                  np.where(u < p_died + p_lama + 0.015, "Transferred", "Home")))
    p_follow = np.where(adm_type == "Elective", 0.80, 0.62) - np.where(payer == "Self-pay", 0.15, 0.0)
    followup = (rng.random(n) < p_follow) & (disposition == "Home")

    # --- 30-day readmission (the "truth" the ML model will try to learn) ---
    dept_eff = {"General Medicine": .10, "Cardiology": .35, "Orthopaedics": -.20, "Paediatrics": -.20,
                "Obstetrics & Gynaecology": -.60, "Neurology": .15, "Oncology": .55, "General Surgery": -.10}
    short_stay = (los < 0.5 * mean_los) & (severity >= 3)
    logit = (-2.85 + 0.30 * (severity - 1) + 0.20 * comorb + 0.38 * prior + 0.012 * (age - 50)
             + pd.Series(dept).map(dept_eff).values + 0.9 * (disposition == "Left against advice")
             + 0.35 * icu - 0.75 * followup + 0.45 * short_stay + 0.15 * (payer == "Self-pay"))
    readmit = (rng.random(n) < 1 / (1 + np.exp(-logit))) & (disposition != "Died")

    # --- emergency waiting time & satisfaction ---
    er_wait = np.where(adm_type == "Emergency",
                       rng.gamma(2.0, (8 + 20 * load ** 3) / 2.0) * np.array([1.3, 1.0, 0.6, 0.25])[severity - 1], np.nan)
    sat_latent = 4.35 - 0.010 * np.nan_to_num(er_wait) - 0.05 * np.maximum(los - 5, 0) + rng.normal(0, 0.6, n)
    satisfaction = np.clip(np.round(sat_latent), 1, 5)
    satisfaction = np.where((rng.random(n) < 0.55) & (disposition != "Died"), satisfaction, np.nan)

    # --- billing ---
    icu_days = np.where(icu, np.ceil(los * 0.4), 0)
    room = D.room_rate.values * (los - icu_days) + 3 * D.room_rate.values * icu_days
    doctor_fees = 1500 * los
    medicines = 0.6 * D.room_rate.values * los * rng.lognormal(0, 0.25, n)
    procedure = proc_cost * rng.lognormal(0, 0.15, n)
    bill = np.round(room + doctor_fees + medicines + procedure, -1)
    covered = np.round(bill * pd.Series(payer).map(COVERAGE).values, -1)

    # --- doctors ---
    first = ["Ananya", "Rohan", "Priya", "Vikram", "Meera", "Arjun", "Kavya", "Siddharth", "Ishita", "Rahul",
             "Neha", "Aditya", "Sneha", "Karthik", "Pooja", "Nikhil", "Divya", "Manish", "Lakshmi", "Farhan",
             "Riya", "Sanjay", "Aisha", "Varun"]
    last = ["Sharma", "Iyer", "Reddy", "Nair", "Patel", "Menon", "Gupta", "Rao", "Das", "Kulkarni",
            "Bose", "Singh", "Mehta", "Pillai", "Joshi", "Khan"]
    doc_rows, k = [], 1
    for name in DEPT_NAMES:
        for j in range(6):
            doc_rows.append(dict(doctor_id=f"D{k:03d}", name=f"Dr. {rng.choice(first)} {rng.choice(last)}",
                                 department=name, experience_years=int(rng.integers(3, 30)),
                                 opd_fee=int(rng.choice([500, 700, 800, 1000, 1200]))))
            k += 1
    doctors = pd.DataFrame(doc_rows)
    doc_ids = {name: doctors.loc[doctors.department == name, "doctor_id"].values for name in DEPT_NAMES}
    doctor_id = np.empty(n, dtype=object)
    for name in DEPT_NAMES:
        mask = np.where(dept == name)[0]
        w = rng.dirichlet(np.ones(6) * 4)
        doctor_id[mask] = rng.choice(doc_ids[name], size=len(mask), p=w)

    adm = pd.DataFrame(dict(
        admit_date=admit, discharge_date=discharge, department=dept, diagnosis=diagnosis, doctor_id=doctor_id,
        age=age, gender=gender, admission_type=adm_type, severity=severity, comorbidities=comorb,
        prior_admissions_12m=prior, icu_stay=icu, length_of_stay=los, insurance=payer,
        discharge_disposition=disposition, followup_scheduled=followup, readmitted_30d=readmit.astype(float),
        er_wait_min=np.round(er_wait, 1), satisfaction=satisfaction, bill_amount=bill,
        insurance_covered=covered, patient_payable=bill - covered))
    adm["severity_label"] = adm.severity.map(SEVERITY_LABELS)
    adm["age_group"] = pd.cut(adm.age, [-1, 14, 29, 44, 59, 74, 200],
                              labels=["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]).astype(str)

    # Status as of DATA_END: discharge after today = still in hospital
    today = pd.Timestamp(DATA_END)
    adm["status"] = np.where(adm.discharge_date > today, "Admitted", "Discharged")
    # Readmission is only known 30 days after discharge
    pending = (adm.status == "Admitted") | (adm.discharge_date > today - pd.Timedelta(days=30))
    adm.loc[pending, "readmitted_30d"] = np.nan

    # Daily bed census per department (patient counted on every night from admission to discharge)
    all_dates = dates
    census = {}
    for name in DEPT_NAMES:
        sub = adm[adm.department == name]
        s = (sub.admit_date - all_dates[0]).dt.days.values
        e = (sub.discharge_date - all_dates[0]).dt.days.values
        diff = np.zeros(len(all_dates) + 1, dtype=int)
        np.add.at(diff, np.clip(s, 0, len(all_dates)), 1)
        np.add.at(diff, np.clip(e, 0, len(all_dates)), -1)
        census[name] = np.cumsum(diff)[:-1]
    census = pd.DataFrame(census, index=all_dates)

    # Drop the burn-in period
    keep = adm.admit_date >= pd.Timestamp(DATA_START)
    adm = adm[keep].sort_values("admit_date").reset_index(drop=True)
    census = census.loc[DATA_START:DATA_END]
    adm.insert(0, "admission_id", [f"A{i:06d}" for i in range(1, len(adm) + 1)])
    adm.insert(1, "patient_id", [f"P{x:06d}" for x in rng.choice(900000, size=len(adm), replace=False) + 100000])
    return adm, doctors, census


# ============================================================
# 2. Hospital Management System
# ============================================================
DEPT_CODE = {"General Medicine": "GM", "Cardiology": "CAR", "Orthopaedics": "ORT", "Paediatrics": "PAE",
             "Obstetrics & Gynaecology": "OBG", "Neurology": "NEU", "Oncology": "ONC", "General Surgery": "SUR"}
PROCEDURE_COST = {d: cost for items in DIAGNOSES.values() for (d, _, cost, _) in items}
ROOM_RATE = dict(zip(DEPT.department, DEPT.room_rate))
BASE_LOS = dict(zip(DEPT.department, DEPT.base_los))


@dataclass
class Patient:
    patient_id: str
    name: str
    age: int
    gender: str
    phone: str = ""
    insurance: str = "Self-pay"
    registered_on: pd.Timestamp = None


class HospitalManagementSystem:
    OPD_SLOTS = [f"{h:02d}:{m:02d}" for h in (9, 10, 11, 12) for m in (0, 20, 40)] + \
                [f"{h:02d}:{m:02d}" for h in (16, 17, 18) for m in (0, 20, 40)]

    def __init__(self, name, doctors, dept_beds, current_inpatients, today, rng):
        self.name, self.today, self.rng = name, pd.Timestamp(today), rng
        self.doctors = doctors.set_index("doctor_id")
        self.patients, self.appointments, self.admissions = {}, {}, {}
        self._pid, self._aid, self._adm = itertools.count(1), itertools.count(1), itertools.count(1)
        self.beds = {d: {f"{DEPT_CODE[d]}-{i:02d}": None for i in range(1, n + 1)} for d, n in dept_beds.items()}
        self.waitlist = {d: [] for d in dept_beds}
        self.discharged = []
        # Load the patients who are in hospital "today"
        for r in current_inpatients.itertuples():
            pid = r.patient_id
            self.patients[pid] = Patient(pid, f"Patient {pid}", r.age, r.gender, "", r.insurance, r.admit_date)
            self._place(dict(admission_id=r.admission_id, patient_id=pid, department=r.department,
                             diagnosis=r.diagnosis, severity=int(r.severity), admit_date=r.admit_date, bed=None))
        # Pre-book about 55% of OPD slots for the next 7 days, so booking is realistic
        for day in pd.date_range(self.today + pd.Timedelta(days=1), periods=7):
            for doc_id in self.doctors.index:
                for t in self.OPD_SLOTS:
                    if rng.random() < 0.55:
                        self._add_appointment("WALK-IN", doc_id, day, t, status="Booked (existing)")

    # ---------- internal helpers ----------
    def _add_appointment(self, patient_id, doctor_id, day, time, status="Booked"):
        appt_id = f"OPD{next(self._aid):05d}"
        self.appointments[appt_id] = dict(appointment_id=appt_id, patient_id=patient_id, doctor_id=doctor_id,
                                          doctor=self.doctors.loc[doctor_id, "name"],
                                          department=self.doctors.loc[doctor_id, "department"],
                                          date=pd.Timestamp(day).normalize(), time=time, status=status)
        return self.appointments[appt_id]

    def _place(self, adm):
        """Put an admission into a free bed, or on the waiting list."""
        free = [b for b, occ in self.beds[adm["department"]].items() if occ is None]
        self.admissions[adm["admission_id"]] = adm
        if free:
            adm["bed"] = free[0]
            self.beds[adm["department"]][free[0]] = adm["admission_id"]
        else:
            adm["bed"] = None
            self.waitlist[adm["department"]].append(adm["admission_id"])
        return adm

    # ---------- public API ----------
    def register_patient(self, name, age, gender, phone="", insurance="Self-pay"):
        pid = f"NP{next(self._pid):05d}"
        self.patients[pid] = Patient(pid, name, int(age), gender, phone, insurance, self.today)
        return self.patients[pid]

    def book_appointment(self, patient_id, department, date=None, doctor_id=None):
        """First free OPD slot from `date` onwards (up to 14 days), least-busy doctor first."""
        if patient_id not in self.patients:
            raise ValueError(f"Unknown patient {patient_id}. Register the patient first.")
        start = pd.Timestamp(date) if date else self.today + pd.Timedelta(days=1)
        docs = [doctor_id] if doctor_id else list(self.doctors.index[self.doctors.department == department])
        booked = {(a["doctor_id"], a["date"], a["time"]) for a in self.appointments.values() if a["status"] != "Cancelled"}
        for day in pd.date_range(start, periods=14):
            load = {d: sum((d, day, t) in booked for t in self.OPD_SLOTS) for d in docs}
            for d in sorted(docs, key=load.get):
                for t in self.OPD_SLOTS:
                    if (d, day, t) not in booked:
                        return self._add_appointment(patient_id, d, day, t)
        raise RuntimeError(f"No free OPD slot in {department} for the next 14 days")

    def cancel_appointment(self, appointment_id):
        self.appointments[appointment_id]["status"] = "Cancelled"
        return self.appointments[appointment_id]

    def admit_patient(self, patient_id, department, diagnosis, severity=2, admit_date=None):
        adm = dict(admission_id=f"NA{next(self._adm):05d}", patient_id=patient_id, department=department,
                   diagnosis=diagnosis, severity=int(severity),
                   admit_date=pd.Timestamp(admit_date) if admit_date else self.today, bed=None)
        return self._place(adm)

    def discharge_patient(self, admission_id, discharge_date=None):
        adm = self.admissions.pop(admission_id)
        if adm["bed"] is None:
            raise ValueError("This patient is still on the waiting list and has no bed yet")
        adm["discharge_date"] = pd.Timestamp(discharge_date) if discharge_date else self.today + pd.Timedelta(
            days=max(1, round(BASE_LOS[adm["department"]] * [0.6, 0.9, 1.35, 2.0][adm["severity"] - 1])))
        self.beds[adm["department"]][adm["bed"]] = None
        bill = self.generate_bill(adm)
        self.discharged.append(adm)
        moved = None
        if self.waitlist[adm["department"]]:                       # next waiting patient gets the bed
            nxt = self.admissions[self.waitlist[adm["department"]].pop(0)]
            nxt["bed"] = adm["bed"]
            self.beds[adm["department"]][adm["bed"]] = nxt["admission_id"]
            moved = nxt["admission_id"]
        return bill, moved

    def generate_bill(self, adm):
        days = max(1, (adm["discharge_date"] - adm["admit_date"]).days)
        rate = ROOM_RATE[adm["department"]]
        icu_days = math.ceil(days * 0.4) if adm["severity"] == 4 else 0
        p = self.patients.get(adm["patient_id"])
        payer = p.insurance if p else "Self-pay"
        items = [("Ward room charges", f"{days - icu_days} day(s) × {fmt_inr(rate)}", (days - icu_days) * rate),
                 ("ICU charges", f"{icu_days} day(s) × {fmt_inr(3 * rate)}", icu_days * 3 * rate),
                 ("Doctor visits", f"{days} day(s) × {fmt_inr(1500)}", days * 1500),
                 ("Nursing care", f"{days} day(s) × {fmt_inr(600)}", days * 600),
                 ("Lab & diagnostics", "tests", 2500 + 800 * days),
                 ("Medicines & consumables", "estimated", round(0.6 * rate * days, -1)),
                 ("Procedure / surgery", adm["diagnosis"], PROCEDURE_COST.get(adm["diagnosis"], 0))]
        bill = pd.DataFrame(items, columns=["item", "details", "amount"])
        bill = bill[bill.amount > 0].reset_index(drop=True)
        total = bill.amount.sum()
        covered = round(total * COVERAGE[payer], -1)
        bill.loc[len(bill)] = ["Total bill", "", total]
        bill.loc[len(bill)] = [f"Covered by {payer}", f"{COVERAGE[payer]:.0%}", -covered]
        bill.loc[len(bill)] = ["Patient pays", "", total - covered]
        bill["amount"] = bill.amount.map(fmt_inr)
        return bill

    def bed_status(self):
        rows = []
        for d, beds in self.beds.items():
            occ = sum(v is not None for v in beds.values())
            rows.append(dict(department=d, beds=len(beds), occupied=occ, available=len(beds) - occ,
                             waiting_for_bed=len(self.waitlist[d]), occupancy_pct=100 * occ / len(beds)))
        df = pd.DataFrame(rows)
        tot = dict(department="TOTAL", beds=df.beds.sum(), occupied=df.occupied.sum(), available=df.available.sum(),
                   waiting_for_bed=df.waiting_for_bed.sum(), occupancy_pct=100 * df.occupied.sum() / df.beds.sum())
        return pd.concat([df, pd.DataFrame([tot])], ignore_index=True)

    def doctor_schedule(self, day):
        day = pd.Timestamp(day).normalize()
        ap = pd.DataFrame([a for a in self.appointments.values() if a["date"] == day and a["status"] != "Cancelled"])
        sched = self.doctors.reset_index()[["doctor_id", "name", "department"]].copy()
        cnt = ap.groupby("doctor_id").size() if len(ap) else pd.Series(dtype=int)
        sched["booked_slots"] = sched.doctor_id.map(cnt).fillna(0).astype(int)
        sched["free_slots"] = len(self.OPD_SLOTS) - sched.booked_slots
        return sched

    def appointments_table(self, only_new=True):
        df = pd.DataFrame(self.appointments.values())
        return df[df.patient_id != "WALK-IN"] if only_new else df

    def bed_board(self):
        bs = self.bed_status().iloc[:-1].sort_values("beds")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=bs.department, x=bs.occupied, name="Occupied", orientation="h", marker_color=BLUE,
                             hovertemplate="%{y}<br>Occupied: %{x}<extra></extra>"))
        fig.add_trace(go.Bar(y=bs.department, x=bs.available, name="Available", orientation="h", marker_color="#dcdcdc",
                             hovertemplate="%{y}<br>Available: %{x}<extra></extra>",
                             text=[f"{o}/{b} · {p:.0f}%" + (f" · {w} waiting" if w else "")
                                   for o, b, p, w in zip(bs.occupied, bs.beds, bs.occupancy_pct, bs.waiting_for_bed)],
                             textposition="outside", textfont=dict(color=INK2, size=12), cliponaxis=False))
        fig.update_layout(barmode="stack", height=380, title=f"Live bed board · {self.today:%d %b %Y}",
                          xaxis_title="Beds", margin=dict(l=190, r=150, t=95, b=50), bargap=0.25)
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        return fig


# ============================================================
# 3. Dashboard
# ============================================================
ALL = "All departments"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def period_metrics(A, cen, beds, start, end):
    adm = A[(A.admit_date >= start) & (A.admit_date <= end)]
    dis = A[(A.status == "Discharged") & (A.discharge_date >= start) & (A.discharge_date <= end)]
    rd = A[(A.discharge_date >= start - pd.Timedelta(days=30)) & (A.discharge_date <= end - pd.Timedelta(days=30))
           & A.readmitted_30d.notna()]
    er = adm.er_wait_min.dropna()
    return dict(admissions=len(adm),
                alos=dis.length_of_stay.mean() if len(dis) else np.nan,
                occupancy=100 * cen.loc[start:end].mean() / beds if len(cen.loc[start:end]) else np.nan,
                readmit=100 * rd.readmitted_30d.mean() if len(rd) else np.nan,
                revenue=dis.bill_amount.sum(),
                er_wait=er.mean() if len(er) else np.nan,
                satisfaction=adm.satisfaction.mean(),
                mortality=100 * (dis.discharge_disposition == "Died").mean() if len(dis) else np.nan)


def fig_trends(A, cen, beds, start):
    s = A.groupby("admit_date").size().reindex(pd.date_range(start, TODAY), fill_value=0)
    roll = s.rolling(7, min_periods=1).mean()
    occ = 100 * cen.loc[start:TODAY] / beds
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        subplot_titles=("Admissions per day", "Bed occupancy (%)"))
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Daily admissions", mode="lines",
                             line=dict(color=MUTED, width=1), hovertemplate="%{x|%a %d %b %Y}: %{y}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="7-day average", mode="lines",
                             line=dict(color=BLUE, width=2), hovertemplate="7-day avg: %{y:.1f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=occ.index, y=occ.values, name="Occupancy", mode="lines", showlegend=False,
                             line=dict(color=BLUE, width=2), hovertemplate="%{x|%d %b %Y}: %{y:.1f}%<extra></extra>"), 2, 1)
    fig.add_hline(y=85, row=2, col=1, line=dict(color=STATUS["serious"], width=1.5),
                  annotation_text="85% safe-occupancy limit", annotation_position="top left",
                  annotation_font_color=INK2, annotation_font_size=11)
    tidy(fig)
    fig.update_layout(height=560, title="Activity trends", hovermode="x unified")
    return fig


def fig_breakdown(A, start, dept):
    dis = A[(A.status == "Discharged") & (A.discharge_date >= start)]
    adm = A[A.admit_date >= start]
    rd = A[(A.discharge_date >= start - pd.Timedelta(days=30)) & A.readmitted_30d.notna()]
    by = "department" if dept == ALL else "diagnosis"
    g = pd.DataFrame({
        "Admissions": adm.groupby(by).size(),
        "Avg stay (days)": dis.groupby(by).length_of_stay.mean(),
        "Readmission rate (%)": 100 * rd.groupby(by).readmitted_30d.mean(),
        "Avg bill (₹ thousand)": dis.groupby(by).bill_amount.mean() / 1000,
    }).fillna(0).sort_values("Admissions", ascending=False)
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=list(g.columns))
    overall = {"Avg stay (days)": dis.length_of_stay.mean(), "Readmission rate (%)": 100 * rd.readmitted_30d.mean(),
               "Avg bill (₹ thousand)": dis.bill_amount.mean() / 1000}
    for i, col in enumerate(g.columns, start=1):
        fmt = ",.0f" if col == "Admissions" else ".1f"
        fig.add_trace(go.Bar(y=g.index, x=g[col], orientation="h", marker_color=BLUE, showlegend=False, name=col,
                             hovertemplate="%{y}<br>" + col + ": %{x:" + fmt + "}<extra></extra>"), 1, i)
        if col in overall and not np.isnan(overall[col]):
            fig.add_vline(x=overall[col], row=1, col=i, line=dict(color=INK2, width=1))
    fig.update_yaxes(categoryorder="array", categoryarray=list(g.index[::-1]))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    title = "By department" if dept == ALL else f"{dept} · by diagnosis"
    tidy(fig)
    fig.update_layout(height=max(360, 130 + 38 * len(g)), margin=dict(l=200, r=30, t=95, b=40),
                      title=title + "  <span style='font-size:12px;color:#666'>(grey line = overall average)</span>")
    return fig, g


def fig_patients(A, start):
    adm = A[A.admit_date >= start]
    order = ["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]
    pyr = adm.groupby(["age_group", "gender"]).size().unstack(fill_value=0).reindex(order, fill_value=0)
    male = pyr.get("Male", pd.Series(0, index=order))
    female = pyr.get("Female", pd.Series(0, index=order))
    s = A.groupby("admit_date").size().reindex(pd.date_range(start, TODAY), fill_value=0)
    hm = pd.DataFrame({"n": s.values, "wd": s.index.dayofweek, "month": s.index.to_period("M")})
    piv = hm.pivot_table(index="wd", columns="month", values="n", aggfunc="mean").reindex(range(7))
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.12,
                        subplot_titles=("Patients by age group & gender", "Average admissions per day · weekday × month"))
    fig.add_trace(go.Bar(y=order, x=-male.values, name="Male", orientation="h", marker_color=BLUE,
                         customdata=male.values, hovertemplate="Male %{y}: %{customdata:,}<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(y=order, x=female.values, name="Female", orientation="h", marker_color=ORANGE,
                         customdata=female.values, hovertemplate="Female %{y}: %{customdata:,}<extra></extra>"), 1, 1)
    mx = max(male.max(), female.max(), 1)
    step = 10 ** max(0, int(np.log10(mx))) * (1 if mx / 10 ** int(np.log10(mx)) < 4 else 2)
    ticks = np.arange(-math.ceil(mx / step) * step, math.ceil(mx / step) * step + 1, step)
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{abs(t):,.0f}" for t in ticks], showgrid=True, gridcolor=GRID, row=1, col=1)
    fig.add_trace(go.Heatmap(z=piv.values, x=[p.strftime("%b %y") for p in piv.columns], y=WEEKDAYS,
                             colorscale=BLUE_SCALE, xgap=2, ygap=2, showscale=True,
                             colorbar=dict(title=dict(text="per day", font=dict(color=INK2)), thickness=12, len=0.85, x=1.0),
                             hovertemplate="%{y}, %{x}: %{z:.1f} admissions/day<extra></extra>"), 1, 2)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=2)
    fig.update_xaxes(showline=False, ticks="", row=1, col=2)
    tidy(fig)
    fig.update_layout(barmode="relative", height=420, title="Who are our patients, and when do they come?",
                      bargap=0.2, margin=dict(l=60, r=90, t=95, b=50))
    return fig


def fig_finance(A, start, days, dept):
    dis = A[(A.status == "Discharged") & (A.discharge_date >= start)]
    freq, label = ("W-MON", "Weekly") if (days is not None and days <= 90) else ("MS", "Monthly")
    rev = dis.groupby([pd.Grouper(key="discharge_date", freq=freq), "insurance"]).bill_amount.sum().unstack(fill_value=0) / 1e5
    by = "department" if dept == ALL else "diagnosis"
    pay = dis.groupby(["insurance"]).bill_amount.sum() / dis.bill_amount.sum() * 100
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.10,
                        subplot_titles=(f"{label} revenue by payer (₹ lakh)", "Share of revenue by payer (%)"))
    for p in PAYERS:
        if p in rev.columns:
            fig.add_trace(go.Bar(x=rev.index, y=rev[p], name=p, marker=dict(color=PAYER_COLORS[p], line=dict(color="#ffffff", width=1)),
                                 hovertemplate=p + " · %{x|%d %b %Y}: ₹%{y:,.1f} L<extra></extra>"), 1, 1)
    pay = pay.reindex(PAYERS).fillna(0)
    fig.add_trace(go.Bar(y=pay.index, x=pay.values, orientation="h", showlegend=False,
                         marker=dict(color=[PAYER_COLORS[p] for p in pay.index]),
                         text=[f"{v:.0f}%" for v in pay.values], textposition="outside", cliponaxis=False,
                         textfont=dict(color=INK2), hovertemplate="%{y}: %{x:.1f}%<extra></extra>"), 1, 2)
    fig.update_yaxes(categoryorder="array", categoryarray=PAYERS[::-1], showgrid=False, row=1, col=2)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, row=1, col=2)
    tidy(fig)
    fig.update_layout(barmode="stack", height=420, title="Finance", margin=dict(l=60, r=50, t=95, b=50))
    return fig


def dashboard_kpis(admissions, census, dept, days):
    """KPI values for a department and period, compared with the period before it.
    Returns (filtered admissions, census series, beds, period start, list of KPI dicts)."""
    days = days or None                     # 0 or None = all time
    A = admissions if dept == ALL else admissions[admissions.department == dept]
    cen = census.sum(axis=1) if dept == ALL else census[dept]
    beds = TOTAL_BEDS if dept == ALL else DEPT_BEDS[dept]
    start = pd.Timestamp(DATA_START) if days is None else TODAY - pd.Timedelta(days=days - 1)
    cur = period_metrics(A, cen, beds, start, TODAY)
    if days is None:
        prev = {k: None for k in cur}
    else:
        prev = period_metrics(A, cen, beds, start - pd.Timedelta(days=days), start - pd.Timedelta(days=1))

    def rel(k): return pct_change(cur[k], prev[k]) if prev[k] is not None else None
    def pts(k): return (cur[k] - prev[k]) if prev[k] is not None and not np.isnan(prev[k]) else None

    cards = [
        dict(label="Admissions", value=f"{cur['admissions']:,}", delta=rel("admissions"), good_when=None,
             note=f"{cur['admissions'] / ((TODAY - start).days + 1):.1f} per day"),
        dict(label="Average length of stay", value=f"{cur['alos']:.2f} days", delta=rel("alos"), good_when="down"),
        dict(label="Bed occupancy", value=f"{cur['occupancy']:.1f}%", delta=pts("occupancy"), delta_unit=" pts",
             good_when=None, note=f"{beds} beds. Above 100% means overflow beds were used."),
        dict(label="30-day readmission rate", value=f"{cur['readmit']:.1f}%", delta=pts("readmit"), delta_unit=" pts",
             good_when="down", note="Uses discharges up to 30 days ago."),
        dict(label="Revenue (discharged bills)", value=fmt_money(cur["revenue"]), delta=rel("revenue"), good_when="up"),
        dict(label="Emergency wait to see doctor",
             value=f"{cur['er_wait']:.0f} min" if not np.isnan(cur["er_wait"]) else "—",
             delta=rel("er_wait"), good_when="down"),
        dict(label="Patient satisfaction", value=f"{cur['satisfaction']:.2f} / 5", delta=rel("satisfaction"), good_when="up"),
        dict(label="In-hospital mortality", value=f"{cur['mortality']:.2f}%", delta=pts("mortality"), delta_unit=" pts",
             good_when="down"),
    ]
    return A, cen, beds, start, cards


def top_diagnoses(A, start, n=12):
    dis = A[(A.status == "Discharged") & (A.discharge_date >= start)]
    rd = A[(A.discharge_date >= start - pd.Timedelta(days=30)) & A.readmitted_30d.notna()]
    t = dis.groupby(["diagnosis", "department"]).agg(
        discharges=("admission_id", "size"), avg_stay_days=("length_of_stay", "mean"),
        mortality_pct=("discharge_disposition", lambda x: 100 * (x == "Died").mean()),
        avg_bill=("bill_amount", "mean"), revenue=("bill_amount", "sum")).reset_index()
    t["readmission_pct"] = t.diagnosis.map(100 * rd.groupby("diagnosis").readmitted_30d.mean())
    t = t.sort_values("discharges", ascending=False).head(n)
    return t[["diagnosis", "department", "discharges", "avg_stay_days", "readmission_pct",
              "mortality_pct", "avg_bill", "revenue"]]


# ============================================================
# 4. Emergency Department simulation
# ============================================================
TRIAGE = pd.DataFrame({
    "level":         [1, 2, 3, 4, 5],
    "name":          ["1 · Resuscitation", "2 · Emergent", "3 · Urgent", "4 · Less urgent", "5 · Non-urgent"],
    "share":         [0.05, 0.15, 0.35, 0.30, 0.15],
    "target_min":    [10, 15, 30, 60, 120],      # max wait to see a doctor
    "consult_mean":  [60, 45, 35, 25, 15],       # doctor time, minutes
    "p_tests":       [0.90, 0.80, 0.60, 0.35, 0.10],
    "p_admit":       [0.90, 0.60, 0.30, 0.10, 0.02],
    "patience_mean": [np.inf, np.inf, 480, 240, 180],   # how long before leaving without being seen
})
# Relative arrival rate for each hour of the day (late-morning and evening peaks)
HOURLY = np.array([0.75, 0.60, 0.50, 0.42, 0.40, 0.45, 0.60, 0.85, 1.15, 1.40, 1.55, 1.60,
                   1.50, 1.35, 1.25, 1.20, 1.25, 1.35, 1.45, 1.50, 1.40, 1.20, 1.00, 0.85])
HOURLY = HOURLY / HOURLY.mean()
ED_DEFAULTS = dict(arrivals_per_day=140, n_doctors=5, n_nurses=2, n_beds=110, mean_stay_days=2.5, days=30)


def _lognormal(r, mean, cv, size):
    sigma = np.sqrt(np.log(1 + cv ** 2))
    return r.lognormal(np.log(mean) - sigma ** 2 / 2, sigma, size)


def simulate_ed(arrivals_per_day=140, n_doctors=5, n_nurses=2, n_beds=110, mean_stay_days=2.5,
                days=30, warmup_days=3, seed=7):
    r = np.random.default_rng(seed)
    T0, T1 = warmup_days * 1440, (warmup_days + days) * 1440
    T_STOP = T1 + 2 * 1440                      # let the last patients finish

    # ---- arrivals: non-homogeneous Poisson process (thinning) ----
    rate_max = arrivals_per_day / 1440 * HOURLY.max()
    cand = np.sort(r.uniform(0, T1, r.poisson(rate_max * T1)))
    arrival = cand[r.random(len(cand)) < HOURLY[(cand // 60).astype(int) % 24] / HOURLY.max()]
    n = len(arrival)
    level = r.choice(TRIAGE.level.values, size=n, p=TRIAGE.share.values)
    L = TRIAGE.set_index("level")
    triage_t = _lognormal(r, 6, 0.5, n)
    consult = _lognormal(r, L.consult_mean.loc[level].values, 0.6, n)
    tests = np.where(r.random(n) < L.p_tests.loc[level].values, _lognormal(r, 50, 0.5, n), 0.0)
    admit = r.random(n) < L.p_admit.loc[level].values
    patience = r.gamma(3.0, np.where(np.isinf(L.patience_mean.loc[level].values), 1.0,
                                     L.patience_mean.loc[level].values) / 3.0)
    patience[np.isinf(L.patience_mean.loc[level].values)] = np.inf
    stay = r.gamma(2.0, mean_stay_days * 1440 / 2.0, n)

    # ---- state ----
    nan = np.full(n, np.nan)
    t_dq, t_doc, t_doc_end, t_dec, t_bed, t_exit = (nan.copy() for _ in range(6))
    lwbs = np.zeros(n, dtype=bool)
    nurses, doctors, beds = n_nurses, n_doctors, n_beds
    triage_q, doc_q, bed_q = [], [], []          # triage FIFO (list as queue), priority heaps
    tq_head = 0
    seq = itertools.count()
    ev = [(arrival[i], next(seq), 0, i) for i in range(n)]
    heapq.heapify(ev)

    # wards are not empty on day 0: start with a realistic number of occupied beds
    exp_census = arrivals_per_day * (TRIAGE.share * TRIAGE.p_admit).sum() * mean_stay_days
    init_release = r.gamma(1.5, 0.5 * mean_stay_days * 1440, min(n_beds, r.poisson(exp_census)))
    for tr in init_release:
        heapq.heappush(ev, (tr, next(seq), 4, -1))
    beds -= len(init_release)

    def push(t, kind, i):
        heapq.heappush(ev, (t, next(seq), kind, i))

    def join_doctor_queue(i, t):
        t_dq[i] = t
        heapq.heappush(doc_q, (level[i], t, next(seq), i))

    def call_doctors(t):
        nonlocal doctors
        while doctors > 0 and doc_q:
            _, tq, _, i = heapq.heappop(doc_q)
            if t - tq > patience[i]:            # gave up while waiting
                lwbs[i], t_exit[i] = True, tq + patience[i]
                continue
            doctors -= 1
            t_doc[i] = t
            push(t + consult[i], 2, i)

    def give_bed(i, t):
        nonlocal beds
        beds -= 1
        t_bed[i] = t_exit[i] = t
        push(t + stay[i], 4, i)

    def decide(i, t):
        t_dec[i] = t
        if admit[i]:
            if beds > 0:
                give_bed(i, t)
            else:
                heapq.heappush(bed_q, (level[i], t, next(seq), i))
        else:
            t_exit[i] = t

    while ev:
        t, _, kind, i = heapq.heappop(ev)
        if t > T_STOP:
            break
        if kind == 0:                                   # arrival
            if level[i] == 1:                           # resuscitation skips triage
                join_doctor_queue(i, t); call_doctors(t)
            elif nurses > 0:
                nurses -= 1; push(t + triage_t[i], 1, i)
            else:
                triage_q.append(i)
        elif kind == 1:                                 # triage finished
            nurses += 1
            if tq_head < len(triage_q):
                j = triage_q[tq_head]; tq_head += 1
                nurses -= 1; push(t + triage_t[j], 1, j)
            join_doctor_queue(i, t); call_doctors(t)
        elif kind == 2:                                 # consultation finished
            doctors += 1
            t_doc_end[i] = t
            if tests[i] > 0:
                push(t + tests[i], 3, i)
            else:
                decide(i, t)
            call_doctors(t)
        elif kind == 3:                                 # tests finished
            decide(i, t)
        elif kind == 4:                                 # ward bed released
            beds += 1
            if bed_q:
                _, _, _, j = heapq.heappop(bed_q)
                give_bed(j, t)

    # patients still queuing for a doctor at the end who ran out of patience
    waiting = np.isnan(t_doc) & ~lwbs & ~np.isnan(t_dq)
    gone = waiting & (T_STOP - t_dq > patience)
    lwbs[gone], t_exit[gone] = True, t_dq[gone] + patience[gone]

    # ---------- results (patients who arrived after the warm-up) ----------
    m = (arrival >= T0) & (arrival < T1)
    seen = m & ~np.isnan(t_doc)
    wait = t_doc - arrival
    ed_stay = np.where(np.isnan(t_exit), T_STOP, t_exit) - arrival
    board = np.where(np.isnan(t_bed), T_STOP, t_bed) - t_dec
    adm_m = m & admit & ~np.isnan(t_dec)
    busy = np.clip(np.minimum(t_doc_end, T1), T0, None) - np.clip(t_doc, T0, T1)
    util = np.nansum(np.where(busy > 0, busy, 0)) / (n_doctors * (T1 - T0)) * 100

    grid = np.arange(T0, T1 + 1, 60.0)
    cnt = lambda x: np.searchsorted(np.sort(x[~np.isnan(x)]), grid, side="right")
    in_ed = cnt(arrival) - cnt(np.where(np.isnan(t_exit), np.inf, t_exit))
    boarding = cnt(np.where(admit, t_dec, np.nan)) - cnt(t_bed)
    bed_end = t_bed + stay
    occupied = (len(init_release) - np.searchsorted(np.sort(init_release), grid, side="right")) + cnt(t_bed) - cnt(bed_end)
    series = pd.DataFrame({"day": (grid - T0) / 1440, "in_ed": in_ed, "boarding": boarding, "beds_occupied": occupied})

    lv = pd.DataFrame({"level": level[m], "wait": wait[m], "seen": seen[m], "lwbs": lwbs[m]})
    by_level = lv.groupby("level").agg(patients=("level", "size"), avg_wait=("wait", "mean"),
                                       p90_wait=("wait", lambda x: np.nanpercentile(x, 90) if x.notna().any() else np.nan),
                                       lwbs_pct=("lwbs", lambda x: 100 * x.mean())).reset_index()
    by_level = by_level.merge(TRIAGE[["level", "name", "target_min"]], on="level")
    lv["target"] = lv.level.map(TRIAGE.set_index("level").target_min)
    by_level["within_target_pct"] = by_level.level.map(
        lv.assign(ok=lv.wait <= lv.target).groupby("level").ok.mean() * 100)
    hr = pd.DataFrame({"hour": ((arrival[m] // 60) % 24).astype(int), "wait": wait[m]})
    by_hour = hr.groupby("hour").agg(arrivals=("hour", "size"), avg_wait=("wait", "mean")).reindex(range(24))
    by_hour["arrivals"] = by_hour.arrivals / days

    summary = dict(
        patients=int(m.sum()), per_day=m.sum() / days,
        avg_wait=np.nanmean(wait[seen]), p90_wait=np.nanpercentile(wait[seen], 90) if seen.any() else np.nan,
        within_4h=100 * np.mean(ed_stay[m] <= 240), lwbs=100 * lwbs[m].mean(),
        avg_boarding_h=np.mean(board[adm_m]) / 60 if adm_m.any() else 0.0,
        doctor_util=util, bed_occ=100 * series.beds_occupied.mean() / n_beds,
        admitted=int(adm_m.sum()))
    return dict(summary=summary, by_level=by_level, by_hour=by_hour, series=series,
                params=dict(arrivals_per_day=arrivals_per_day, n_doctors=n_doctors, n_nurses=n_nurses,
                            n_beds=n_beds, mean_stay_days=mean_stay_days, days=days))


def scenario_sweep(param, values, base=None, reps=3):
    base = dict(base or ED_DEFAULTS)
    rows = []
    for v in values:
        runs = [simulate_ed(**{**base, param: v, "seed": 100 + k})["summary"] for k in range(reps)]
        rows.append({param: v, **{m: np.mean([r[m] for r in runs]) for m in runs[0]}})
    return pd.DataFrame(rows)


def recommend(df, param, rule):
    ok = df[rule(df)]
    return int(ok[param].min()) if len(ok) else None


def sweep_fig(df, param, xlabel, panels, rec, title):
    fig = make_subplots(rows=1, cols=len(panels), horizontal_spacing=0.12, subplot_titles=[p[1] for p in panels])
    for c, (col, _, target) in enumerate(panels, start=1):
        fig.add_trace(go.Scatter(x=df[param], y=df[col], mode="lines+markers", showlegend=False,
                                 line=dict(color=BLUE, width=2), marker=dict(size=8, color=BLUE, line=dict(color="#fff", width=2)),
                                 hovertemplate=xlabel + " %{x}: %{y:.1f}<extra></extra>"), 1, c)
        if target is not None:
            fig.add_hline(y=target, row=1, col=c, line=dict(color=STATUS["serious"], width=1.5),
                          annotation_text=f"target {target}", annotation_position="top right",
                          annotation_font_color=INK2, annotation_font_size=11)
        if rec is not None:
            fig.add_vline(x=rec, row=1, col=c, line=dict(color=STATUS["good"], width=1.5))
        fig.update_xaxes(title_text=xlabel, row=1, col=c)
    tidy(fig)
    fig.update_layout(height=400, title=title + (f"  ·  green line = recommended ({rec})" if rec else ""))
    return fig


def sim_results(res):
    """KPI dicts and three figures for one simulation run."""
    s, bl, bh, ser, p = res["summary"], res["by_level"], res["by_hour"], res["series"], res["params"]
    cards = [
        dict(label="Patients arrived", value=f"{s['patients']:,}", note=f"{s['per_day']:.0f} per day over {p['days']} days"),
        dict(label="Average wait to see a doctor", value=f"{s['avg_wait']:.0f} min", note="Aim: under 30 min"),
        dict(label="90th percentile wait", value=f"{s['p90_wait']:.0f} min", note="1 in 10 patients waits longer"),
        dict(label="Finished in ED within 4 hours", value=f"{s['within_4h']:.1f}%", note="Aim: 95% or more"),
        dict(label="Left without being seen", value=f"{s['lwbs']:.1f}%", note="Aim: under 2%"),
        dict(label="Average wait for a ward bed", value=f"{s['avg_boarding_h']:.1f} h", note=f"{s['admitted']:,} admitted patients"),
        dict(label="Doctor utilisation", value=f"{s['doctor_util']:.0f}%", note=f"{p['n_doctors']} doctors on duty"),
        dict(label="Ward bed occupancy", value=f"{s['bed_occ']:.0f}%", note=f"{p['n_beds']} beds for ED admissions"),
    ]

    f1 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                       subplot_titles=("Patients inside the Emergency Department", "Ward beds occupied"))
    f1.add_trace(go.Scatter(x=ser.day, y=ser.in_ed, mode="lines", name="In ED", line=dict(color=BLUE, width=2),
                            hovertemplate="Day %{x:.1f}: %{y} patients in ED<extra></extra>"), 1, 1)
    f1.add_trace(go.Scatter(x=ser.day, y=ser.boarding, mode="lines", name="Of whom waiting for a bed",
                            line=dict(color=ORANGE, width=2), hovertemplate="Day %{x:.1f}: %{y} waiting for a bed<extra></extra>"), 1, 1)
    f1.add_trace(go.Scatter(x=ser.day, y=ser.beds_occupied, mode="lines", name="Beds occupied", showlegend=False,
                            line=dict(color=BLUE, width=2), hovertemplate="Day %{x:.1f}: %{y} beds occupied<extra></extra>"), 2, 1)
    f1.add_hline(y=p["n_beds"], row=2, col=1, line=dict(color=STATUS["critical"], width=1.5),
                 annotation_text=f"capacity {p['n_beds']} beds", annotation_position="bottom left",
                 annotation_font_color=INK2, annotation_font_size=11)
    f1.update_xaxes(title_text="Day of simulation", row=2, col=1)
    tidy(f1)
    f1.update_layout(height=540, title="How crowded does it get?", hovermode="x unified")

    f2 = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                       subplot_titles=("Wait to see a doctor by triage level (min)", "Patients seen within target time (%)"))
    f2.add_trace(go.Bar(x=bl.name, y=bl.avg_wait, name="Average wait", marker_color=BLUE,
                        hovertemplate="%{x}<br>Average: %{y:.0f} min<extra></extra>"), 1, 1)
    f2.add_trace(go.Bar(x=bl.name, y=bl.p90_wait, name="90th percentile wait", marker_color=ORANGE,
                        hovertemplate="%{x}<br>90th percentile: %{y:.0f} min<extra></extra>"), 1, 1)
    f2.add_trace(go.Scatter(x=bl.name, y=bl.target_min, name="Target", mode="markers",
                            marker=dict(symbol="line-ew", size=26, color=INK, line=dict(width=2, color=INK)),
                            hovertemplate="%{x}<br>Target: %{y} min<extra></extra>"), 1, 1)
    colors = [STATUS["good"] if v >= 90 else (STATUS["warning"] if v >= 75 else STATUS["critical"]) for v in bl.within_target_pct]
    icons = ["✓" if v >= 90 else ("!" if v >= 75 else "✗") for v in bl.within_target_pct]
    f2.add_trace(go.Bar(x=bl.name, y=bl.within_target_pct, name="Within target", showlegend=False, marker_color=colors,
                        text=[f"{i} {v:.0f}%" for i, v in zip(icons, bl.within_target_pct)], textposition="outside",
                        cliponaxis=False, textfont=dict(color=INK), hovertemplate="%{x}: %{y:.1f}% within target<extra></extra>"), 1, 2)
    f2.update_yaxes(range=[0, 112], row=1, col=2)
    tidy(f2)
    f2.update_layout(height=430, title="Who waits, and are targets met?", barmode="group",
                     margin=dict(l=60, r=30, t=95, b=90))

    f3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                       subplot_titles=("Arrivals per hour (average day)", "Average wait for a doctor by arrival hour (min)"))
    f3.add_trace(go.Bar(x=bh.index, y=bh.arrivals, marker_color=BLUE, showlegend=False,
                        hovertemplate="%{x}:00 · %{y:.1f} arrivals<extra></extra>"), 1, 1)
    f3.add_trace(go.Bar(x=bh.index, y=bh.avg_wait, marker_color=BLUE, showlegend=False,
                        hovertemplate="%{x}:00 · %{y:.0f} min wait<extra></extra>"), 2, 1)
    f3.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 2)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)])
    f3.update_xaxes(title_text="Hour of the day", row=2, col=1)
    tidy(f3)
    f3.update_layout(height=500, title="Peak hours drive the waiting", bargap=0.2)
    return cards, [f1, f2, f3]


# ============================================================
# 5. Machine learning: readmission risk and length of stay
# ============================================================
RA_CAT = ["department", "gender", "admission_type", "insurance", "discharge_disposition"]
RA_NUM = ["age", "severity", "comorbidities", "prior_admissions_12m", "length_of_stay", "icu_stay", "followup_scheduled"]
LOS_CAT = ["department", "diagnosis", "gender", "admission_type", "insurance"]
LOS_NUM = ["age", "severity", "comorbidities", "prior_admissions_12m"]
FEATURE_NAMES = {"prior_admissions_12m": "Admissions in last 12 months", "comorbidities": "Number of other illnesses",
                 "followup_scheduled": "Follow-up appointment booked", "discharge_disposition": "How the patient left",
                 "length_of_stay": "Length of stay", "icu_stay": "ICU stay", "admission_type": "Admission type"}


def make_pre(cat, num):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                              ("num", StandardScaler(), num)])


def train_readmission(admissions, seed=42):
    """Train 3 models on older discharges and test them on the most recent 6 months."""
    ml = admissions[(admissions.status == "Discharged") & admissions.readmitted_30d.notna()
                    & (admissions.discharge_disposition != "Died")].copy()
    ml[["icu_stay", "followup_scheduled"]] = ml[["icu_stay", "followup_scheduled"]].astype(int)
    ml["readmitted_30d"] = ml.readmitted_30d.astype(int)
    split_date = ml.discharge_date.max() - pd.Timedelta(days=182)
    train, test = ml[ml.discharge_date <= split_date], ml[ml.discharge_date > split_date]
    Xtr, ytr, Xte, yte = train[RA_CAT + RA_NUM], train.readmitted_30d, test[RA_CAT + RA_NUM], test.readmitted_30d
    models = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=20, n_jobs=-1,
                                                random_state=seed),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                            l2_regularization=1.0, random_state=seed),
    }
    fitted, rows, probs = {}, [], {}
    for name, model in models.items():
        pipe = Pipeline([("pre", make_pre(RA_CAT, RA_NUM)), ("model", model)]).fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        flagged = p >= np.quantile(p, 0.80)              # the riskiest 20% of discharges
        fitted[name], probs[name] = pipe, p
        rows.append(dict(model=name, roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
                         brier=brier_score_loss(yte, p),
                         caught_pct=100 * (flagged & (yte == 1)).sum() / (yte == 1).sum(),
                         precision_pct=100 * yte[flagged].mean()))
    results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best = results.iloc[0].model
    return dict(models=fitted, results=results, best=best, best_model=fitted[best], probs=probs, y_test=yte,
                test=test, n_train=len(train), split_date=split_date, base_rate=100 * yte.mean())


def readmission_fig(r):
    yte, p_best = r["y_test"], r["probs"][r["best"]]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("ROC curve (higher and further left = better)",
                                        f"Actual readmission rate by predicted risk tier · {r['best']}"))
    res = r["results"].set_index("model")
    for i, name in enumerate(r["probs"]):
        fpr, tpr, _ = roc_curve(yte, r["probs"][name])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {res.loc[name, 'roc_auc']:.3f})",
                                 line=dict(color=PALETTE[i], width=2),
                                 hovertemplate=name + "<br>False alarms %{x:.0%} · caught %{y:.0%}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=AXIS, width=1),
                             hoverinfo="skip"), 1, 1)
    tiers = pd.cut(p_best, [0, 0.10, 0.20, 1.0], labels=["Low (<10%)", "Medium (10–20%)", "High (≥20%)"], include_lowest=True)
    tier_df = pd.DataFrame({"tier": tiers, "y": yte.values}).groupby("tier", observed=False).agg(
        patients=("y", "size"), rate=("y", "mean"))
    tier_df["rate"] *= 100
    fig.add_trace(go.Bar(x=tier_df.index.astype(str), y=tier_df.rate, showlegend=False,
                         marker_color=[STATUS["good"], STATUS["warning"], STATUS["critical"]],
                         text=[f"{ic} {v:.1f}% · {n:,} patients" for ic, v, n in zip(["✓", "!", "✗"], tier_df.rate, tier_df.patients)],
                         textposition="outside", cliponaxis=False, textfont=dict(color=INK),
                         hovertemplate="%{x}: %{y:.1f}% readmitted<extra></extra>"), 1, 2)
    fig.update_xaxes(title_text="False-alarm rate", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Readmissions caught", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="% readmitted within 30 days", range=[0, tier_df.rate.max() * 1.25], row=1, col=2)
    tidy(fig)
    fig.update_layout(height=470, title="How good is the readmission model?",
                      legend=dict(orientation="v", yref="paper", y=0.02, yanchor="bottom", x=0.44, xanchor="right",
                                  bgcolor="rgba(255,255,255,0.85)"))
    return fig


def importance_fig(r, seed=42):
    """Permutation importance: how much the AUC drops when a feature is shuffled."""
    samp = r["test"].sample(min(4000, len(r["test"])), random_state=seed)
    imp = permutation_importance(r["best_model"], samp[RA_CAT + RA_NUM], samp.readmitted_30d, scoring="roc_auc",
                                 n_repeats=5, random_state=seed, n_jobs=-1)
    imp = pd.Series(imp.importances_mean, index=RA_CAT + RA_NUM).sort_values()
    fig = go.Figure(go.Bar(y=[FEATURE_NAMES.get(c, c.replace("_", " ").capitalize()) for c in imp.index], x=imp.values,
                           orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: AUC drops by %{x:.4f} when shuffled<extra></extra>"))
    fig.update_layout(height=430, title=f"What drives readmission risk? ({r['best']})",
                      xaxis_title="Drop in ROC AUC when this feature is shuffled (bigger = more important)",
                      margin=dict(l=220, r=30, t=70, b=60))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return fig


def train_los(admissions, split_date, seed=42):
    """Length-of-stay model using only what is known at admission."""
    df = admissions[admissions.status == "Discharged"]
    tr, te = df[df.discharge_date <= split_date], df[df.discharge_date > split_date]
    model = Pipeline([("pre", make_pre(LOS_CAT, LOS_NUM)),
                      ("model", HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                                              random_state=seed))])
    model.fit(tr[LOS_CAT + LOS_NUM], tr.length_of_stay)
    pred = model.predict(te[LOS_CAT + LOS_NUM])
    baseline = te.diagnosis.map(tr.groupby("diagnosis").length_of_stay.median())     # usual stay for the diagnosis
    cmp_ = pd.DataFrame({"department": te.department.values, "Actual": te.length_of_stay.values, "Predicted": pred}) \
        .groupby("department")[["Actual", "Predicted"]].mean().sort_values("Actual", ascending=False)
    return dict(model=model, mae_model=mean_absolute_error(te.length_of_stay, pred),
                mae_base=mean_absolute_error(te.length_of_stay, baseline), r2=r2_score(te.length_of_stay, pred),
                compare=cmp_, n_test=len(te),
                dept_avg=admissions.groupby("department").length_of_stay.mean().to_dict())


def los_fig(l):
    c = l["compare"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=c.index, y=c.Actual, name="Actual average stay", marker_color=BLUE,
                         hovertemplate="%{x}<br>Actual: %{y:.2f} days<extra></extra>"))
    fig.add_trace(go.Bar(x=c.index, y=c.Predicted, name="Predicted average stay", marker_color=ORANGE,
                         hovertemplate="%{x}<br>Predicted: %{y:.2f} days<extra></extra>"))
    fig.update_layout(barmode="group", height=420, title="Predicted vs actual length of stay by department (unseen patients)",
                      yaxis_title="Days", bargap=0.25, margin=dict(l=60, r=30, t=95, b=110))
    return fig


def predict_patient(r, l, v):
    """v: dict with the patient's details. Returns predicted stay, risk with and without follow-up, tier and tips."""
    row = pd.DataFrame([v])
    stay = float(l["model"].predict(row[LOS_CAT + LOS_NUM])[0])
    row["length_of_stay"] = max(1, round(stay))
    row["icu_stay"] = int(v["icu_stay"])
    risk = {}
    for fu in (0, 1):
        row["followup_scheduled"] = fu if v["discharge_disposition"] == "Home" else 0
        risk[fu] = 100 * r["best_model"].predict_proba(row[RA_CAT + RA_NUM])[0, 1]
    tier = "High" if risk[0] >= 20 else ("Medium" if risk[0] >= 10 else "Low")
    tips = []
    if tier != "Low":
        tips += ["Book a follow-up OPD visit within 7 days of discharge before the patient leaves.",
                 "Make a phone call 48–72 hours after discharge to check medicines and symptoms."]
    if v["prior_admissions_12m"] >= 2:
        tips.append("Frequent admissions: refer to a care coordinator or a chronic-disease clinic.")
    if v["discharge_disposition"] == "Left against advice":
        tips.append("Left against advice: give clear warning signs and a contact number.")
    return dict(stay=stay, risk=risk[0], risk_followup=risk[1], tier=tier, tips=tips)


# ============================================================
# 6. Demand forecast: admissions -> bed census -> beds and nurses
# ============================================================
NURSE_RATIO = {"General Medicine": 6, "Cardiology": 4, "Orthopaedics": 6, "Paediatrics": 4,
               "Obstetrics & Gynaecology": 4, "Neurology": 4, "Oncology": 5, "General Surgery": 5}  # patients per nurse per shift
ORIGIN = pd.Timestamp(DATA_START)


def calendar_features(dates):
    doy = dates.dayofyear.values
    X = {"trend": (dates - ORIGIN).days.values / 365.25}
    for k in range(1, 5):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    for d in range(1, 7):
        X[f"dow{d}"] = (dates.dayofweek == d).astype(float)
    return pd.DataFrame(X, index=dates)


def fit_forecast(y, train_idx, pred_idx):
    m = PoissonRegressor(alpha=1e-5, max_iter=3000).fit(calendar_features(train_idx), y.loc[train_idx])
    fitted_ = m.predict(calendar_features(train_idx))
    phi = max(1.0, np.mean((y.loc[train_idx] - fitted_) ** 2 / fitted_))     # over-dispersion
    return pd.Series(m.predict(calendar_features(pred_idx)), index=pred_idx), phi


def run_forecast(admissions, census, horizon=60, target_occupancy=0.85):
    hist_idx = pd.date_range(DATA_START, DATA_END)
    adm_by_dept = admissions.pivot_table(index="admit_date", columns="department", values="admission_id",
                                         aggfunc="count").reindex(index=hist_idx, columns=DEPT_NAMES).fillna(0)
    y = adm_by_dept.sum(axis=1)
    future_idx = pd.date_range(TODAY + pd.Timedelta(days=1), periods=horizon)

    # backtest on the last 60 days
    bt_idx, tr_idx = hist_idx[-60:], hist_idx[:-60]
    bt_fc, _ = fit_forecast(y, tr_idx, bt_idx)
    naive = y.shift(7).loc[bt_idx]                                       # "same day last week"
    mape = lambda a, f: 100 * np.mean(np.abs(a - f) / np.maximum(a, 1))
    bt = dict(idx=bt_idx, actual=y.loc[bt_idx], model=bt_fc, naive=naive,
              model_mae=mean_absolute_error(y.loc[bt_idx], bt_fc), naive_mae=mean_absolute_error(y.loc[bt_idx], naive),
              model_mape=mape(y.loc[bt_idx], bt_fc), naive_mape=mape(y.loc[bt_idx], naive))

    # forecast: total + each department (scaled to add up to the total)
    fc, phi = fit_forecast(y, hist_idx, future_idx)
    lo, hi = np.maximum(0, fc - 1.96 * np.sqrt(phi * fc)), fc + 1.96 * np.sqrt(phi * fc)
    fc_dept = pd.DataFrame({d: fit_forecast(adm_by_dept[d], hist_idx, future_idx)[0] for d in DEPT_NAMES})
    fc_dept = fc_dept.mul(fc / fc_dept.sum(axis=1), axis=0)

    # admissions -> bed census with each department's length-of-stay survival curve
    recent = admissions[(admissions.admit_date > TODAY - pd.Timedelta(days=365)) & (admissions.status == "Discharged")]
    K = 46
    cen_fc, cen_var = {}, {}
    for d in DEPT_NAMES:
        surv = np.array([(recent.loc[recent.department == d, "length_of_stay"] > k).mean() for k in range(K)])
        a = pd.concat([adm_by_dept[d], fc_dept[d]])
        is_fc = pd.Series(np.r_[np.zeros(len(hist_idx)), np.ones(horizon)], index=a.index)
        cen_fc[d] = sum(a.shift(k).fillna(0) * surv[k] for k in range(K)).loc[future_idx]
        cen_var[d] = sum((a * is_fc * phi).shift(k).fillna(0) * surv[k] ** 2 for k in range(K)).loc[future_idx]
    cen_fc, cen_var = pd.DataFrame(cen_fc), pd.DataFrame(cen_var)
    cen_total = cen_fc.sum(axis=1)
    cen_hi = cen_total + 1.96 * np.sqrt(cen_var.sum(axis=1) + cen_total)

    # department plan for the next 30 days
    nxt = cen_fc.iloc[:30]
    plan = pd.DataFrame({"department": DEPT_NAMES,
                         "expected_admissions": fc_dept.iloc[:30].sum().values.round(0),
                         "avg_beds_occupied": nxt.mean().values,
                         "busy_day_beds_occupied": nxt.quantile(0.9).values,       # 9 days in 10 are below this
                         "beds_available": [DEPT_BEDS[d] for d in DEPT_NAMES]})
    plan["beds_needed_at_target"] = np.ceil(plan.busy_day_beds_occupied / target_occupancy).astype(int)
    plan["extra_beds_needed"] = np.maximum(0, plan.beds_needed_at_target - plan.beds_available)
    plan["busy_day_occupancy_pct"] = 100 * plan.busy_day_beds_occupied / plan.beds_available
    plan["nurses_per_shift"] = [math.ceil(p / NURSE_RATIO[d]) for p, d in zip(plan.busy_day_beds_occupied, plan.department)]
    plan["status"] = ["✗ Short of beds" if o > 100 else ("! Above safe limit" if o > 100 * target_occupancy else "✓ OK")
                      for o in plan.busy_day_occupancy_pct]
    plan = plan.sort_values("busy_day_occupancy_pct", ascending=False).reset_index(drop=True)

    first30 = future_idx[:30] - pd.DateOffset(years=1)
    last_year = y.loc[first30].sum() if first30[0] >= ORIGIN else np.nan
    peak_day = cen_total.idxmax()
    return dict(y=y, future_idx=future_idx, fc=fc, lo=lo, hi=hi, fc_dept=fc_dept, cen_fc=cen_fc, cen_total=cen_total,
                cen_hi=cen_hi, plan=plan, bt=bt, last_year=last_year, peak_day=peak_day,
                nurses_peak=sum(math.ceil(cen_fc.loc[peak_day, d] / NURSE_RATIO[d]) for d in DEPT_NAMES),
                horizon=horizon, target=target_occupancy)


def forecast_figs(f, census):
    y, fi = f["y"], f["future_idx"]
    h = y.loc[TODAY - pd.Timedelta(days=240):]
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines", name="Actual admissions", line=dict(color=MUTED, width=1),
                            hovertemplate="%{x|%a %d %b %Y}: %{y}<extra></extra>"))
    f1.add_trace(go.Scatter(x=h.index, y=h.rolling(7, min_periods=1).mean(), mode="lines", name="Actual · 7-day average",
                            line=dict(color=INK2, width=2), hovertemplate="7-day avg %{y:.1f}<extra></extra>"))
    f1.add_trace(go.Scatter(x=list(fi) + list(fi[::-1]), y=list(f["hi"]) + list(f["lo"][::-1]), fill="toself",
                            fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="95% range", hoverinfo="skip"))
    f1.add_trace(go.Scatter(x=fi, y=f["fc"], mode="lines", name="Forecast", line=dict(color=BLUE, width=2),
                            hovertemplate="%{x|%a %d %b %Y}: %{y:.0f} expected<extra></extra>"))
    f1.add_vline(x=TODAY.to_pydatetime(), line=dict(color=AXIS, width=1))
    f1.add_annotation(x=TODAY.to_pydatetime(), y=1.0, yref="paper", text="today", showarrow=False,
                      xanchor="left", yanchor="top", font=dict(color=INK2, size=11))
    f1.update_layout(height=440, title="Daily admissions: last 8 months and the forecast", yaxis_title="Admissions per day",
                     hovermode="x unified")

    bt = f["bt"]
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=bt["idx"], y=bt["actual"], mode="lines+markers", name="Actual", line=dict(color=INK2, width=2),
                            marker=dict(size=8, color=INK2, line=dict(color="#fff", width=2))))
    f2.add_trace(go.Scatter(x=bt["idx"], y=bt["model"], mode="lines", name=f"Model forecast (error {bt['model_mape']:.1f}%)",
                            line=dict(color=BLUE, width=2)))
    f2.add_trace(go.Scatter(x=bt["idx"], y=bt["naive"], mode="lines", name=f"Same day last week (error {bt['naive_mape']:.1f}%)",
                            line=dict(color=ORANGE, width=2)))
    f2.update_layout(height=400, title="Backtest: how would the model have done over the last 60 days?",
                     yaxis_title="Admissions per day", hovermode="x unified")

    hc = census.sum(axis=1).loc[TODAY - pd.Timedelta(days=120):]
    ct, chi = f["cen_total"], f["cen_hi"]
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=hc.index, y=hc.values, mode="lines", name="Actual beds occupied", line=dict(color=INK2, width=2)))
    f3.add_trace(go.Scatter(x=list(fi) + list(fi[::-1]), y=list(chi) + list(np.maximum(0, 2 * ct - chi)[::-1]),
                            fill="toself", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="95% range",
                            hoverinfo="skip"))
    f3.add_trace(go.Scatter(x=fi, y=ct, mode="lines", name="Forecast beds occupied", line=dict(color=BLUE, width=2),
                            hovertemplate="%{x|%a %d %b}: %{y:.0f} beds<extra></extra>"))
    f3.add_hline(y=TOTAL_BEDS, line=dict(color=STATUS["critical"], width=1.5), annotation_text=f"All {TOTAL_BEDS} beds",
                 annotation_position="top left", annotation_font_color=INK2, annotation_font_size=11)
    f3.add_hline(y=TOTAL_BEDS * f["target"], line=dict(color=STATUS["serious"], width=1.5),
                 annotation_text=f"{f['target']:.0%} safe limit", annotation_position="bottom left",
                 annotation_font_color=INK2, annotation_font_size=11)
    f3.update_layout(height=440, title="Bed census forecast (all wards)", yaxis_title="Beds occupied", hovermode="x unified",
                     yaxis_range=[min(hc.min(), ct.min()) * 0.85, TOTAL_BEDS * 1.08])
    return [f1, f2, f3]
