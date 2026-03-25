import pandas as pd
import numpy as np

FEATURE_KEYS = ["after_hours_login", "file_access", "usb_usage", "job_sites"]


class CertEmployee:
    def __init__(self, user_id, baseline):
        self.id = user_id
        self.role = "Employee"  # no roles in CERT

        self.baseline = baseline.copy()
        self.current  = baseline.copy()

        self.risk_score = 0
        self.risk_label = "Low"
        self.risk_history = []
        self.anomaly_score = 0


# ---------------------------------------------------------
# Load CERT r1 features (from your Colab output CSV)
# ---------------------------------------------------------
def load_cert_features(path):
    df = pd.read_csv(path)

    # Ensure required columns exist
    for f in FEATURE_KEYS:
        if f not in df.columns:
            df[f] = 0.0

    return df


# ---------------------------------------------------------
# Convert to employees
# ---------------------------------------------------------
def build_employees_from_cert(df):
    employees = {}

    # baseline = first observation per user
    first_rows = df.sort_values("day").groupby("user").first().reset_index()

    for _, row in first_rows.iterrows():
        baseline = {f: float(row[f]) for f in FEATURE_KEYS}
        emp = CertEmployee(row["user"], baseline)
        employees[row["user"]] = emp

    return employees


# ---------------------------------------------------------
# Update employees per day (simulation replacement)
# ---------------------------------------------------------
def update_from_cert_day(df_day, employees):
    for _, row in df_day.iterrows():
        user = row["user"]

        if user not in employees:
            continue

        emp = employees[user]

        emp.current = {
            "after_hours_login": float(row.get("after_hours_login", 0)),
            "file_access": float(row.get("file_access", 0)),
            "usb_usage": float(row.get("usb_usage", 0)),
            "job_sites": float(row.get("job_sites", 0)),
        }