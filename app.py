import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ──────────────────────────────────────────────
# Konfigurasi halaman
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection – Insurance Claim",
    page_icon="🛡️",
    layout="wide",
)

# ──────────────────────────────────────────────
# Opsi kategori setiap fitur
# ──────────────────────────────────────────────
CATEGORIES = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "DayOfWeek": ["Monday", "Tuesday", "Wednesday", "Thursday",
                  "Friday", "Saturday", "Sunday"],
    "Make": ["Honda", "Toyota", "Ford", "Mazda", "Chevrolet", "Pontiac",
             "Accura", "Dodge", "Mercury", "Jaguar", "Nisson", "VW",
             "Saab", "Saturn", "Porche", "BMW", "Mecedes", "Ferrari", "Lexus"],
    "AccidentArea": ["Urban", "Rural"],
    "DayOfWeekClaimed": ["Monday", "Tuesday", "Wednesday", "Thursday",
                         "Friday", "Saturday", "Sunday", "0"],
    "MonthClaimed": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "0"],
    "Sex": ["Male", "Female"],
    "MaritalStatus": ["Single", "Married", "Widow", "Divorced"],
    "Fault": ["Policy Holder", "Third Party"],
    "PolicyType": ["Sport - Liability", "Sport - Collision", "Sport - All Perils",
                   "Sedan - Liability", "Sedan - Collision", "Sedan - All Perils",
                   "Utility - Liability", "Utility - Collision", "Utility - All Perils"],
    "VehicleCategory": ["Sport", "Sedan", "Utility"],
    "VehiclePrice": ["less than 20000", "20000 to 29000", "30000 to 39000",
                     "40000 to 59000", "60000 to 69000", "more than 69000"],
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days_Policy_Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": ["new", "2 years", "3 years", "4 years", "5 years",
                     "6 years", "7 years", "more than 7"],
    "AgeOfPolicyHolder": ["16 to 17", "18 to 20", "21 to 25", "26 to 30",
                          "31 to 35", "36 to 40", "41 to 50", "51 to 65", "over 65"],
    "PoliceReportFiled": ["No", "Yes"],
    "WitnessPresent": ["No", "Yes"],
    "AgentType": ["External", "Internal"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": ["no change", "under 6 months", "1 year",
                            "2 to 3 years", "4 to 8 years"],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"],
    "BasePolicy": ["Liability", "Collision", "All Perils"],
}

# ──────────────────────────────────────────────
# Load model
# ──────────────────────────────────────────────
MODEL_PATH = "pipe_best_2026_04_20_16_32.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.title("🛡️ Insurance Claim Fraud Detection")
st.markdown(
    "Masukkan data klaim asuransi di bawah ini untuk memprediksi "
    "apakah klaim tersebut berpotensi **fraudulent** atau **legitimate**."
)

if model is None:
    st.warning(
        f"⚠️ File model `{MODEL_PATH}` tidak ditemukan di direktori kerja. "
        "Pastikan file `.pkl` berada di folder yang sama dengan `app.py`."
    )

st.divider()

# ──────────────────────────────────────────────
# Helper: selectbox ringkas
# ──────────────────────────────────────────────
def cat_select(label, key, col_obj=st):
    return col_obj.selectbox(label, CATEGORIES[key], key=key)


# ══════════════════════════════════════════════
# FORM INPUT — dikelompokkan secara logis
# ══════════════════════════════════════════════

# ── 1. Informasi Polis ────────────────────────
st.subheader("📋 Informasi Polis")
c1, c2, c3, c4 = st.columns(4)
policy_number = c1.number_input("Policy Number", min_value=1, value=1, step=1, key="PolicyNumber")
year          = c2.number_input("Year", min_value=1990, max_value=2030, value=1994, step=1, key="Year")
base_policy   = cat_select("Base Policy", "BasePolicy", c3)
policy_type   = cat_select("Policy Type", "PolicyType", c4)

c5, c6, c7 = st.columns(3)
deductible  = c5.selectbox("Deductible", [300, 400, 500, 700], key="Deductible")
agent_type  = cat_select("Agent Type", "AgentType", c6)
month       = cat_select("Month", "Month", c7)

# ── 2. Informasi Pemegang Polis ───────────────
st.subheader("👤 Informasi Pemegang Polis")
c1, c2, c3, c4 = st.columns(4)
sex              = cat_select("Sex", "Sex", c1)
marital_status   = cat_select("Marital Status", "MaritalStatus", c2)
age              = c3.number_input("Age", min_value=16, max_value=100, value=30, step=1, key="Age")
age_policy_holder = cat_select("Age of Policy Holder", "AgeOfPolicyHolder", c4)

c5, c6, c7 = st.columns(3)
driver_rating     = c5.slider("Driver Rating", min_value=1, max_value=4, value=1, key="DriverRating")
address_change    = cat_select("Address Change (Claim)", "AddressChange_Claim", c6)
number_of_cars    = cat_select("Number of Cars", "NumberOfCars", c7)

# ── 3. Informasi Kendaraan ────────────────────
st.subheader("🚗 Informasi Kendaraan")
c1, c2, c3 = st.columns(3)
make              = cat_select("Make", "Make", c1)
vehicle_category  = cat_select("Vehicle Category", "VehicleCategory", c2)
vehicle_price     = cat_select("Vehicle Price", "VehiclePrice", c3)

c4, c5 = st.columns(2)
age_of_vehicle = cat_select("Age of Vehicle", "AgeOfVehicle", c4)

# ── 4. Detail Kecelakaan ─────────────────────
st.subheader("💥 Detail Kecelakaan")
c1, c2, c3 = st.columns(3)
accident_area  = cat_select("Accident Area", "AccidentArea", c1)
day_of_week    = cat_select("Day of Week", "DayOfWeek", c2)
week_of_month  = c3.number_input("Week of Month", min_value=1, max_value=5, value=1, step=1, key="WeekOfMonth")

c4, c5, c6 = st.columns(3)
fault               = cat_select("Fault", "Fault", c4)
police_report_filed = cat_select("Police Report Filed", "PoliceReportFiled", c5)
witness_present     = cat_select("Witness Present", "WitnessPresent", c6)

# ── 5. Detail Klaim ──────────────────────────
st.subheader("📝 Detail Klaim")
c1, c2, c3 = st.columns(3)
day_of_week_claimed  = cat_select("Day of Week Claimed", "DayOfWeekClaimed", c1)
month_claimed        = cat_select("Month Claimed", "MonthClaimed", c2)
week_of_month_claimed = c3.number_input("Week of Month Claimed", min_value=1, max_value=5, value=1, step=1, key="WeekOfMonthClaimed")

c4, c5 = st.columns(2)
days_policy_accident = cat_select("Days: Policy ↔ Accident", "Days_Policy_Accident", c4)
days_policy_claim    = cat_select("Days: Policy ↔ Claim", "Days_Policy_Claim", c5)

c6, c7, c8 = st.columns(3)
past_claims          = cat_select("Past Number of Claims", "PastNumberOfClaims", c6)
num_suppliments      = cat_select("Number of Suppliments", "NumberOfSuppliments", c7)
rep_number           = c8.number_input("Rep Number", min_value=1, max_value=20, value=1, step=1, key="RepNumber")

# ══════════════════════════════════════════════
# Prediksi
# ══════════════════════════════════════════════
st.divider()

if st.button("🔍 Prediksi Klaim", type="primary", use_container_width=True):

    # Susun satu baris DataFrame sesuai urutan kolom asli
    input_data = pd.DataFrame([{
        "Month":                 month,
        "WeekOfMonth":           week_of_month,
        "DayOfWeek":             day_of_week,
        "Make":                  make,
        "AccidentArea":          accident_area,
        "DayOfWeekClaimed":      day_of_week_claimed,
        "MonthClaimed":          month_claimed,
        "WeekOfMonthClaimed":    week_of_month_claimed,
        "Sex":                   sex,
        "MaritalStatus":         marital_status,
        "Age":                   age,
        "Fault":                 fault,
        "PolicyType":            policy_type,
        "VehicleCategory":       vehicle_category,
        "VehiclePrice":          vehicle_price,
        "PolicyNumber":          policy_number,
        "RepNumber":             rep_number,
        "Deductible":            deductible,
        "DriverRating":          driver_rating,
        "Days_Policy_Accident":  days_policy_accident,
        "Days_Policy_Claim":     days_policy_claim,
        "PastNumberOfClaims":    past_claims,
        "AgeOfVehicle":          age_of_vehicle,
        "AgeOfPolicyHolder":     age_policy_holder,
        "PoliceReportFiled":     police_report_filed,
        "WitnessPresent":        witness_present,
        "AgentType":             agent_type,
        "NumberOfSuppliments":   num_suppliments,
        "AddressChange_Claim":   address_change,
        "NumberOfCars":          number_of_cars,
        "Year":                  year,
        "BasePolicy":            base_policy,
    }])

    with st.expander("📄 Lihat Data Input", expanded=False):
        st.dataframe(input_data, use_container_width=True)

    if model is None:
        st.error(f"Model `{MODEL_PATH}` belum tersedia. Tidak dapat melakukan prediksi.")
    else:
        try:
            prediction = model.predict(input_data)[0]

            # Coba ambil probabilitas dari estimator dalam TunedThresholdClassifierCV
            try:
                proba = model.estimator_.predict_proba(input_data)[0]
                prob_fraud = proba[1]
                prob_legit = proba[0]
                has_proba = True
            except Exception:
                has_proba = False

            st.divider()
            st.subheader("📊 Hasil Prediksi")

            if prediction == 1:
                st.error("🚨 **FRAUDULENT** — Klaim ini terindikasi sebagai penipuan.")
            else:
                st.success("✅ **LEGITIMATE** — Klaim ini terindikasi sah.")

            if has_proba:
                col_a, col_b = st.columns(2)
                col_a.metric("Probabilitas Fraud", f"{prob_fraud:.2%}")
                col_b.metric("Probabilitas Legitimate", f"{prob_legit:.2%}")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")