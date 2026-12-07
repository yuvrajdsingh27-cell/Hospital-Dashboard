# 🏥 Hospital Analytics app (Streamlit)

A web app for a fictional hospital. It uses randomly generated (synthetic) data, so there is no real patient data.

| Page | What it does |
|---|---|
| 📊 Dashboard | KPI cards and charts, filtered by department and time period |
| 🛏️ Front desk | Hospital management: register patients, book OPD appointments, admit to beds, discharge with an itemised bill |
| 🚑 ED simulation | Emergency Department simulation, with sliders for doctors, beds and arrivals, plus a what-if analysis |
| 🤖 Predictions | 30-day readmission risk model, length-of-stay model and a patient risk calculator |
| 📈 Forecast | Admissions forecast, turned into beds and nurses needed per department |

## Files

```
hospital-app/
├── app.py                 ← the Streamlit app (the "main file")
├── hospital_core.py       ← all the hospital logic: data, simulation, ML, forecast
├── requirements.txt       ← Python packages Streamlit Cloud installs
├── README.md
└── .streamlit/
    └── config.toml        ← optional: light theme and blue buttons
```

---

## Step 1 · Put the files on GitHub (no command line needed)

1. Sign in at **github.com**. Click **+** (top right) → **New repository**.
2. Name it, for example `hospital-app`. Choose **Public**. Click **Create repository**.
3. On the new page, click the link **uploading an existing file**.
4. Drag in `app.py`, `hospital_core.py`, `requirements.txt` and `README.md`. Click **Commit changes**.
5. *(Optional theme file)* Click **Add file → Create new file**. Type the name `.streamlit/config.toml`. Typing the `/` creates the folder. Paste in the contents of `config.toml` and click **Commit changes**.
   *(On a Mac, the `.streamlit` folder is hidden in Finder. Press `Cmd + Shift + .` to show it.)*

<details>
<summary>Or use git from a terminal</summary>

```bash
cd hospital-app
git init
git add .
git commit -m "Hospital analytics app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/hospital-app.git
git push -u origin main
```
</details>

## Step 2 · Deploy on Streamlit Community Cloud (free)

1. Go to **share.streamlit.io** and sign in with GitHub. Click **Authorize streamlit** when asked.
2. Click **Create app** (top right) → **Yup, I have an app**.
3. Fill in:
   - **Repository:** `YOUR-USERNAME/hospital-app`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL** *(optional)*: pick a name, for example `demo-hospital-analytics`
4. *(Optional)* In **Advanced settings**, keep Python **3.12**.
5. Click **Deploy**. The first build takes a few minutes. Your app will be at `https://<your-name>.streamlit.app`.

## Step 3 · Update the app

Edit any file on GitHub (pencil icon → **Commit changes**) or `git push`. The live app updates by itself within a minute or so.

---

## Run it on your own computer (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | Add the package name to `requirements.txt` and commit. The app rebuilds. |
| "Main module does not exist" | The main file path must be exactly `app.py`, and `app.py` must be at the top level of the repository, not inside a folder. |
| First page load is slow | The ML models are trained the first time (about 10–20 s). After that they are cached. |
| The app is asleep | Free apps go to sleep when nobody uses them for a while. Open the link and click the button to wake it up. |
| Logs | On the live app, click **Manage app** (bottom right) to see the build log and error messages. |

## Change the hospital

At the top of `hospital_core.py`, change `HOSPITAL_NAME` or the dates (`DATA_START`, `DATA_END`). In the app's sidebar, change the **Random seed** to generate a different hospital.
