import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import linregress
from datetime import datetime

st.set_page_config(layout="wide")

# ========================================================
# IMPORTANT EARTHQUAKE REGIONS (Bounding Boxes)
# Format: [min_lat, max_lat, min_lon, max_lon]
# ========================================================

REGIONS = {
    "Global": None,
    "California": [32, 42, -125, -114],
    "Japan": [30, 46, 129, 146],
    "Chile": [-56, -17, -76, -66],
    "Indonesia": [-11, 6, 95, 141],
    "Alaska": [51, 72, -170, -130],
    "Turkey": [35, 43, 25, 45],
    "Mexico": [14, 33, -118, -86],
    "Himalaya": [24, 36, 72, 98],
    "New Zealand": [-48, -33, 165, 180],
}

# =========================================================
# DATA LOADER
# =========================================================

@st.cache_data
def load_data(start_date, end_date, selected_regions):

    all_data = []

    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    for region in selected_regions:

        bounds = REGIONS[region]

        params = {
            "format": "geojson",
            "starttime": start_str,
            "endtime": end_str,
            "minmagnitude": 5.0,
            "limit": 20000
        }

        if bounds is not None:
            params["minlatitude"] = bounds[0]
            params["maxlatitude"] = bounds[1]
            params["minlongitude"] = bounds[2]
            params["maxlongitude"] = bounds[3]

        url = "https://earthquake.usgs.gov/fdsnws/event/1/query"

        try:
            response = requests.get(url, params=params, timeout=30)

            if response.status_code != 200:
                st.error(f"USGS API Error {response.status_code}")
                st.write("Request URL:", response.url)
                return pd.DataFrame()

            data = response.json()

        except Exception as e:
            st.error(f"Request failed: {e}")
            return pd.DataFrame()

        if "features" not in data or len(data["features"]) == 0:
            continue

        for feature in data["features"]:
            props = feature["properties"]
            coords = feature["geometry"]["coordinates"]

            all_data.append({
                "time": datetime.utcfromtimestamp(props["time"] / 1000),
                "magnitude": props["mag"],
                "place": props["place"],
                "depth": coords[2],
                "longitude": coords[0],
                "latitude": coords[1],
                "region": region
            })

    df = pd.DataFrame(all_data)

    if not df.empty:
        df["year"] = df["time"].dt.year
        df["energy"] = 10 ** (1.5 * df["magnitude"])

    return df


# =========================================================
# SIDEBAR CONTROLS
# =========================================================

st.sidebar.title("Earthquake Filters")

MIN_DATE = datetime(1990, 1, 1)
MAX_DATE = datetime.today()

start_date = st.sidebar.date_input(
    "Start Date",
    datetime(2015, 1, 1),
    min_value=MIN_DATE,
    max_value=MAX_DATE
)

end_date = st.sidebar.date_input(
    "End Date",
    MAX_DATE,
    min_value=MIN_DATE,
    max_value=MAX_DATE
)

selected_regions = st.sidebar.multiselect(
    "Select Region(s)",
    list(REGIONS.keys()),
    default=["Global"]
)

# Prevent Global + others combination
if "Global" in selected_regions and len(selected_regions) > 1:
    st.warning("Global cannot be combined with other regions.")
    st.stop()

if not selected_regions:
    st.warning("Please select at least one region.")
    st.stop()

# =========================================================
# LOAD DATA
# =========================================================

df = load_data(start_date, end_date, selected_regions)

if df.empty:
    st.warning("No data returned for selected filters.")
    st.stop()

# =========================================================
# HEADER
# =========================================================

st.title("🌍 Global Earthquake Dashboard (M ≥ 5.0)")

st.markdown(f"""
**Data Source:** USGS Earthquake Catalog  
**Magnitude Threshold:** ≥ 5.0  
**Time Period:** {start_date} to {end_date}  
**Regions Selected:** {", ".join(selected_regions)}  
""")

# =========================================================
# MODULE 1 — MAP
# =========================================================

st.header("1️⃣ Earthquake Map")

fig_map = px.scatter_geo(
    df,
    lat="latitude",
    lon="longitude",
    color="depth",
    size="magnitude",
    hover_name="place",
    projection="natural earth",
    color_continuous_scale="Turbo"
)

st.plotly_chart(fig_map, use_container_width=True)

# =========================================================
# MODULE 2 — GUTENBERG–RICHTER
# =========================================================

st.header("2️⃣ Magnitude–Frequency Distribution")

bins = np.arange(5.0, df["magnitude"].max() + 0.1, 0.1)
hist, edges = np.histogram(df["magnitude"], bins=bins)

cum_counts = np.cumsum(hist[::-1])[::-1]
mag_centers = edges[:-1]

mask = cum_counts > 0
magnitudes = mag_centers[mask]
log_counts = np.log10(cum_counts[mask])

slope, intercept, r_value, _, _ = linregress(magnitudes, log_counts)

fig_gr = go.Figure()

fig_gr.add_trace(go.Scatter(
    x=magnitudes,
    y=log_counts,
    mode="markers",
    name="Observed"
))

fig_gr.add_trace(go.Scatter(
    x=magnitudes,
    y=intercept + slope * magnitudes,
    mode="lines",
    name=f"Fit (b={-slope:.2f})"
))

fig_gr.update_layout(
    xaxis_title="Magnitude",
    yaxis_title="Log10(Cumulative Count)"
)

st.plotly_chart(fig_gr, use_container_width=True)

# =========================================================
# MODULE 3 — YEARLY TRENDS
# =========================================================

st.header("3️⃣ Yearly Trends")

yearly_counts = df.groupby("year").size()
yearly_energy = df.groupby("year")["energy"].sum()

fig_trend = go.Figure()

fig_trend.add_trace(go.Bar(
    x=yearly_counts.index,
    y=yearly_counts.values,
    name="Event Count"
))

fig_trend.add_trace(go.Scatter(
    x=yearly_energy.index,
    y=yearly_energy.values,
    name="Total Energy",
    yaxis="y2"
))

fig_trend.update_layout(
    yaxis=dict(title="Event Count"),
    yaxis2=dict(title="Energy Release", overlaying="y", side="right"),
    xaxis_title="Year"
)

st.plotly_chart(fig_trend, use_container_width=True)

# =========================================================
# MODULE 4 — DEPTH DISTRIBUTION
# =========================================================

st.header("4️⃣ Depth Distribution")

fig_depth = px.histogram(
    df,
    x="depth",
    nbins=40,
    color_discrete_sequence=["darkblue"]
)

fig_depth.update_layout(
    xaxis_title="Depth (km)",
    yaxis_title="Frequency"
)

st.plotly_chart(fig_depth, use_container_width=True)

# =========================================================
# MODULE 5 — RECURRENCE ESTIMATION
# =========================================================

st.header("5️⃣ Recurrence Interval Estimator")

threshold = st.slider("Select Magnitude Threshold", 5.0, 8.5, 6.5, 0.1)

df_large = df[df["magnitude"] >= threshold]

years_span = (df["time"].max() - df["time"].min()).days / 365.25
event_count = len(df_large)

if event_count > 0 and years_span > 0:
    rate = event_count / years_span
    recurrence = 1 / rate

    st.write(f"Estimated annual rate: {rate:.3f} events/year")
    st.write(f"Estimated recurrence interval: {recurrence:.2f} years")

    t = np.linspace(0, recurrence * 3, 200)
    prob = 1 - np.exp(-rate * t)

    fig_rec = go.Figure()
    fig_rec.add_trace(go.Scatter(x=t, y=prob))

    fig_rec.update_layout(
        xaxis_title="Years",
        yaxis_title="Probability of ≥1 Event"
    )

    st.plotly_chart(fig_rec, use_container_width=True)

else:
    st.warning("Not enough events for recurrence estimation.")
