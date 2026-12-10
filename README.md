# HZ-Pain Navigator

[Open the live Streamlit app](https://hz-pain-navigator.streamlit.app/)

A bilingual Streamlit dashboard for 48-hour herpes zoster pain trajectories and repeated rescue opioid risk. It includes a risk calculator, a pain trajectory editor, and temporal-validation charts.

## Run locally

Use Python 3.10 or newer and run these commands from this directory.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, double-click `start.bat` to create a virtual environment, install dependencies, and launch the dashboard. Open [the local dashboard](http://127.0.0.1:8501) if the browser does not open automatically.

The two prediction intervals use separate V4 ridge fits. The app reads exported model and clustering parameters plus aggregate validation results. ROC and precision–recall plots show grouped operating points from the verified original predictions. The cumulative incidence plot uses the original reported time points.

Research use only. Not for stand-alone clinical decision-making.
