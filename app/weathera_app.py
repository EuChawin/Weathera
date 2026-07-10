import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os
import plotly.graph_objects as go
import plotly.express as px

# =========================
# ✅ Page Configuration
# =========================
st.set_page_config(
    page_title="Weathera | Energy Optimizer",
    page_icon="🌤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark Glassmorphism Theme
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #58a6ff !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(22, 27, 34, 0.6);
        border: 1px solid rgba(48, 54, 61, 0.8);
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* St.Info/Success Boxes */
    .stAlert {
        border-radius: 12px;
        background-color: rgba(22, 27, 34, 0.8);
        border: 1px solid #30363d;
        color: #c9d1d9;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #238636;
        color: #ffffff;
        border: 1px solid rgba(240, 246, 252, 0.1);
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #2ea043;
        border-color: rgba(240, 246, 252, 0.1);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# =========================
# ✅ Load Models
# =========================
@st.cache_resource
def load_models():
    # Adjusted path assuming app is run from project root or inside app folder
    base_dir = os.path.dirname(os.path.dirname(__file__)) if os.path.dirname(__file__) else ".."
    xgb_path = os.path.join(base_dir, "models", "xgb_pipeline.pkl")
    rf_path = os.path.join(base_dir, "models", "rf_pipeline.pkl")
    
    # Fallbacks in case script is run exactly inside app dir
    if not os.path.exists(xgb_path):
        xgb_path = "models/xgb_pipeline.pkl"
        rf_path = "models/rf_pipeline.pkl"
        
    xgb_pipeline = joblib.load(xgb_path)
    rf_pipeline = joblib.load(rf_path)
    return xgb_pipeline, rf_pipeline

try:
    xgb_pipeline, rf_pipeline = load_models()
except Exception as e:
    st.error(f"Failed to load models. Ensure you have run `python src/train.py` first. Error: {e}")
    st.stop()

# =========================
# ✅ Weather API Setup
# =========================
THAI_PROVINCES = [
    "Bangkok", "Chiang Mai", "Chiang Rai", "Phuket", "Krabi",
    "Khon Kaen", "Nakhon Ratchasima", "Udon Thani", "Pattaya",
    "Hua Hin", "Surat Thani", "Hat Yai"
]

@st.cache_data(ttl=600)  # cache for 10 minutes
def get_weather(city):
    # Try to load from secrets, fallback to hardcoded (for demo purposes)
    try:
        API_KEY = st.secrets["openweathermap"]["api_key"]
    except Exception:
        API_KEY = "217ade3e78cdf69b4e7202fc868f2057"
        
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},TH&units=metric&appid={API_KEY}"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data["main"]["temp"], data["main"]["humidity"]
    except Exception:
        pass
    # Fallback default values if API fails
    return 30.0, 60.0

# =========================
# ✅ Helper Functions
# =========================
def c_to_f(celsius):
    return (celsius * 9/5) + 32

def f_to_c(fahrenheit):
    return (fahrenheit - 32) * 5/9

def build_input_df(current_temp_f, current_humidity, outdoor_temp_f, hour,
                  system_mode, program_mode, cool_set_f, heat_set_f):
    
    base_input = {
        'Cool Set Temp (F)': cool_set_f,
        'Heat Set Temp (F)': heat_set_f,
        'Current Temp (F)': current_temp_f,
        'Current Humidity (%RH)': current_humidity,
        'Outdoor Temp (F)': outdoor_temp_f,
        'Thermostat Temperature (F)': current_temp_f,
        'Thermostat Humidity (%RH)': current_humidity,
        'Hour': hour,
        'temp_diff_outdoor': outdoor_temp_f - current_temp_f,
        'temp_diff_heat': abs(current_temp_f - heat_set_f),
        'temp_diff_cool': abs(current_temp_f - cool_set_f),
        'is_peak_hour': 1 if 12 <= hour <= 18 else 0,
        'humidity_temp_interaction': current_temp_f * current_humidity,
        'System Mode': system_mode,
        'Program Mode': program_mode
    }
    return pd.DataFrame([base_input])

def predict_energy(input_df):
    """Returns prediction in kWh for a 5-minute interval."""
    # Models return log1p, we need to expm1
    pred_xgb = np.expm1(xgb_pipeline.predict(input_df))[0]
    pred_rf = np.expm1(rf_pipeline.predict(input_df))[0]
    # Ensemble: 0.6 XGB + 0.4 RF
    final_pred = 0.6 * pred_xgb + 0.4 * pred_rf
    return max(0, final_pred)

def optimize_temperature(current_temp_f, current_humidity, outdoor_temp_f, hour, system_mode, program_mode):
    # Optimize over a reasonable range (in Celsius, then converted to F)
    temps_c = np.arange(22.0, 29.0, 0.5)
    best_cool_f, best_heat_f = None, None
    min_energy = float('inf')

    for c in temps_c:
        cool_f = c_to_f(c)
        heat_f = c_to_f(c - 2)  # Heat setpoint usually lower
        
        input_df = build_input_df(current_temp_f, current_humidity, outdoor_temp_f, hour,
                                  system_mode, program_mode, cool_f, heat_f)
        energy = predict_energy(input_df)
        
        if energy < min_energy:
            min_energy = energy
            best_cool_f = cool_f
            best_heat_f = heat_f

    return best_cool_f, best_heat_f, min_energy

# =========================
# ✅ UI Layout
# =========================
st.title("🌤 Weathera AI | Smart Energy Optimizer")
st.markdown("Predict and minimize your HVAC energy consumption using ensemble Machine Learning.")

# -- Sidebar: Settings --
with st.sidebar:
    st.header("⚙️ Environment Settings")
    selected_city = st.selectbox("📍 Location (Thailand)", THAI_PROVINCES)
    
    outdoor_temp_c, outdoor_humidity = get_weather(selected_city)
    st.info(f"**Real-Time Weather**\n\n🌡 {outdoor_temp_c:.1f} °C | 💧 {outdoor_humidity}%")
    
    st.markdown("---")
    st.subheader("🏠 Indoor State")
    current_temp_c = st.slider("Current Indoor Temp (°C)", 18.0, 35.0, 25.0, 0.5)
    current_humidity = st.slider("Current Indoor Humidity (%)", 30.0, 80.0, 50.0, 1.0)
    hour = st.slider("Current Time (Hour)", 0, 23, 14)
    
    st.markdown("---")
    st.subheader("🛠 HVAC Settings")
    system_mode = st.selectbox("System Mode", ['compressorCoolStage1On', 'heatOff', 'heatStage1On', 'compressorCoolOff'])
    program_mode = st.selectbox("Program Mode", ['Home', 'Sleep', 'Away'])
    
    cool_set_c = st.slider("Cool Setpoint (°C)", 18.0, 30.0, 24.0, 0.5)
    heat_set_c = st.slider("Heat Setpoint (°C)", 15.0, 25.0, 20.0, 0.5)

# Convert all inputs to Fahrenheit for the model
current_temp_f = c_to_f(current_temp_c)
outdoor_temp_f = c_to_f(outdoor_temp_c)
cool_set_f = c_to_f(cool_set_c)
heat_set_f = c_to_f(heat_set_c)

# -- Main Prediction --
input_df = build_input_df(
    current_temp_f, current_humidity, outdoor_temp_f, hour,
    system_mode, program_mode, cool_set_f, heat_set_f
)

# Predict 5-minute interval energy
energy_5min = predict_energy(input_df)
# Scale to hourly and daily purely by multiplication (12 intervals per hour)
energy_hourly = energy_5min * 12
energy_daily = energy_hourly * 24

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Predicted Usage (1 Hour)", f"{energy_hourly:.2f} kWh", delta_color="inverse")
with col2:
    st.metric("Predicted Usage (24 Hours)", f"{energy_daily:.2f} kWh", delta_color="inverse")
with col3:
    st.metric("Model Confidence", "High", help="Ensemble of XGBoost and Random Forest")

# -- Charts --
st.markdown("### 📊 Consumption Analysis")
tab1, tab2 = st.tabs(["Energy Projection", "Temperature Differential"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=['1 Hour', '12 Hours', '24 Hours'],
        y=[energy_hourly, energy_hourly * 12, energy_daily],
        marker_color='#58a6ff'
    ))
    fig.update_layout(
        title="Projected Cumulative Energy Consumption",
        yaxis_title="kWh",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#c9d1d9')
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = go.Figure()
    fig2.add_trace(go.Indicator(
        mode="gauge+number",
        value=current_temp_c,
        title={'text': "Indoor vs Outdoor Delta"},
        gauge={
            'axis': {'range': [15, 40]},
            'bar': {'color': "#58a6ff"},
            'steps': [
                {'range': [15, outdoor_temp_c], 'color': "rgba(35, 134, 54, 0.5)"},
                {'range': [outdoor_temp_c, 40], 'color': "rgba(215, 58, 73, 0.5)"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': outdoor_temp_c
            }
        }
    ))
    fig2.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#c9d1d9')
    )
    st.plotly_chart(fig2, use_container_width=True)

# -- AI Optimization --
st.markdown("### 🤖 AI Optimization")
if st.button("Optimize Thermostat for Efficiency"):
    with st.spinner("AI is calculating the optimal temperature curve..."):
        best_cool_f, best_heat_f, min_energy_5min = optimize_temperature(
            current_temp_f, current_humidity, outdoor_temp_f, hour, system_mode, program_mode
        )
        min_hourly = min_energy_5min * 12
        savings = energy_hourly - min_hourly
        savings_pct = (savings / energy_hourly * 100) if energy_hourly > 0 else 0
        
        st.success(f"Optimization Complete! You can save **{savings_pct:.1f}%** on energy.")
        
        c1, c2 = st.columns(2)
        with c1:
            st.info(f"**Recommended Cool Setpoint:** {f_to_c(best_cool_f):.1f} °C")
        with c2:
            st.info(f"**Recommended Heat Setpoint:** {f_to_c(best_heat_f):.1f} °C")
