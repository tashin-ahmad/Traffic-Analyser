import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Set page config
st.set_page_config(
    page_title="Smart City Traffic Analytics System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design System
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #F8FAFC;
    }
    
    /* Premium Card Container */
    .custom-card {
        background-color: #FFFFFF;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
        border: 1px solid #E2E8F0;
        margin-bottom: 24px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .custom-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -4px rgba(0, 0, 0, 0.05);
    }
    
    /* Styled Metrics */
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #1E293B;
    }
    .metric-label {
        font-size: 14px;
        color: #64748B;
        font-weight: 500;
    }
    
    /* Buttons Customization */
    div.stButton > button {
        background-color: #2563EB !important;
        color: white !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2) !important;
        transition: background-color 0.2s ease, transform 0.1s ease !important;
        width: 100%;
    }
    
    div.stButton > button:hover {
        background-color: #1D4ED8 !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 8px -1px rgba(37, 99, 235, 0.3) !important;
    }
    
    div.stButton > button:active {
        transform: translateY(0);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Backend Functions (Kept exactly as is)
@st.cache_data
def data_load():
    df = pd.read_csv("traffic.csv")
    return df

@st.cache_data
def preprocess(df):
    encoder = LabelEncoder()
    df["weather_main"]=encoder.fit_transform(df["weather_main"])
    df["weather_description"]=encoder.fit_transform(df["weather_description"])
    df["date_time"]=pd.to_datetime(df["date_time"],dayfirst=True)
    df["Hours"]=df["date_time"].dt.hour
    df["Day"]=df["date_time"].dt.day
    df["Month"]=df["date_time"].dt.month
    df.drop("date_time",axis=1,inplace=True)
    return df

@st.cache_data
def train_model(x_train,y_train):
    model =RandomForestRegressor(n_estimators=100,random_state=42)
    model.fit(x_train,y_train)
    st.success("Model Trained Successfully")
    return model

# Global Pipeline
with st.spinner("⏳ Loading Traffic Dataset..."):
    df_raw = data_load()

df_clean = df_raw.copy().dropna()

with st.spinner("⚙️ Preprocessing Data..."):
    df_processed = preprocess(df_clean)

x = df_processed.drop("traffic_volume",axis=1)
y = df_processed["traffic_volume"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

with st.spinner("🤖 Training Random Forest Regressor..."):
    model = train_model(x_train,y_train)

pred = model.predict(x_test)
score = r2_score(y_test,pred)

# Prepare mappings
weather_main_categories = sorted(df_raw["weather_main"].unique().tolist())
weather_description_categories = sorted(df_raw["weather_description"].unique().tolist())

weather_main_emojis = {
    'Clear': '☀ Clear',
    'Clouds': '☁ Clouds',
    'Rain': '🌧 Rain',
    'Drizzle': '🌦 Drizzle',
    'Mist': '🌫 Mist',
    'Haze': '🌫 Haze',
    'Fog': '🌫 Fog',
    'Thunderstorm': '🌩 Thunderstorm',
    'Snow': '❄ Snow',
    'Squall': '💨 Squall',
    'Smoke': '🌫 Smoke'
}

ui_to_raw_main = {weather_main_emojis.get(cat, cat): cat for cat in weather_main_categories}
ui_desc_list = [f"⛅ {cat}" for cat in weather_description_categories]
ui_to_raw_desc = {f"⛅ {cat}": cat for cat in weather_description_categories}

# Sidebar Navigation
st.sidebar.markdown(
    """
    <div style="padding-bottom: 20px;">
        <span style="font-size: 24px;">🚦</span>
        <strong style="font-size: 20px; color: #1E293B;">Traffic System</strong>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Dashboard",
        "📂 Dataset",
        "📊 Data Analysis",
        "📈 Visualizations",
        "🚦 Traffic Prediction",
        "🤖 Model Performance",
        "ℹ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size: 11px; color: #64748B; margin-top: 10px; line-height: 1.4;">
        <strong>Smart City Traffic Analytics System</strong><br>
        Version 1.0<br>
        Developed by Mohammad Tashin Ahmad
    </div>
    """,
    unsafe_allow_html=True
)

# Page Rendering
if page == "🏠 Dashboard":
    st.title("🚸 Smart City Traffic Analytics System")
    st.write("Analyze traffic sensor data and predict traffic volume using machine learning algorithms to enable smart city routing and scheduling.")
    
    # 4 KPI Cards in a modern responsive row
    kpi_html = f"""
    <div style="display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 30px; margin-top: 20px;">
        <div style="flex: 1; min-width: 200px; background-color: #FFFFFF; border-radius: 16px; padding: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); border: 1px solid #E2E8F0; border-top: 4px solid #2563EB; text-align: center;">
            <div style="font-size: 14px; color: #64748B; font-weight: 500;">Average Traffic Flow</div>
            <div style="font-size: 26px; font-weight: 700; color: #1E293B; margin-top: 5px;">{df_raw['traffic_volume'].mean():,.0f} <span style="font-size: 14px; font-weight: 500; color: #64748B;">veh/hr</span></div>
        </div>
        <div style="flex: 1; min-width: 200px; background-color: #FFFFFF; border-radius: 16px; padding: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); border: 1px solid #E2E8F0; border-top: 4px solid #10B981; text-align: center;">
            <div style="font-size: 14px; color: #64748B; font-weight: 500;">Average Temperature</div>
            <div style="font-size: 26px; font-weight: 700; color: #1E293B; margin-top: 5px;">{df_raw['temp'].mean() - 273.15:.1f}°C</div>
        </div>
        <div style="flex: 1; min-width: 200px; background-color: #FFFFFF; border-radius: 16px; padding: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); border: 1px solid #E2E8F0; border-top: 4px solid #F59E0B; text-align: center;">
            <div style="font-size: 14px; color: #64748B; font-weight: 500;">Weather Conditions</div>
            <div style="font-size: 26px; font-weight: 700; color: #1E293B; margin-top: 5px;">{df_raw['weather_main'].nunique()} <span style="font-size: 14px; font-weight: 500; color: #64748B;">types</span></div>
        </div>
        <div style="flex: 1; min-width: 200px; background-color: #FFFFFF; border-radius: 16px; padding: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05); border: 1px solid #E2E8F0; border-top: 4px solid #8B5CF6; text-align: center;">
            <div style="font-size: 14px; color: #64748B; font-weight: 500;">Model R² Score</div>
            <div style="font-size: 26px; font-weight: 700; color: #1E293B; margin-top: 5px;">{score:.4f}</div>
        </div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)
    
    st.subheader("📋 Recent Traffic Dataset Preview")
    st.write("A snapshot of the latest traffic records from the smart city sensors.")
    st.dataframe(df_raw.head(10), use_container_width=True)

elif page == "📂 Dataset":
    st.title("📂 Dataset Explorer")
    st.write("Explore different cuts of raw traffic datasets, missing values, summaries, and dimensions.")
    
    with st.expander("👁️ Raw Dataset Overview", expanded=False):
        st.dataframe(df_raw, use_container_width=True)
        
    with st.expander("👁️ Dataset Information & Dimensions", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Rows", f"{df_raw.shape[0]:,}")
            st.metric("Total Columns", df_raw.shape[1])
        with col2:
            st.write("**Dataset Column Names:**")
            st.json(df_raw.columns.tolist())
            
    with st.expander("👁️ Data Types", expanded=False):
        datatype = pd.DataFrame(df_raw.dtypes, columns=["Data Type"]).astype(str)
        st.dataframe(datatype, use_container_width=True)
        
    with st.expander("👁️ Missing Values Analysis", expanded=False):
        missingvalue = pd.DataFrame(df_raw.isnull().sum(), columns=["Missing Values"])
        st.dataframe(missingvalue, use_container_width=True)
        
    with st.expander("👁️ Statistical Summary", expanded=False):
        st.dataframe(df_raw.describe(), use_container_width=True)
        
    with st.expander("👁️ First 10 Rows (Head)", expanded=False):
        st.dataframe(df_raw.head(10), use_container_width=True)
        
    with st.expander("👁️ Last 10 Rows (Tail)", expanded=False):
        st.dataframe(df_raw.tail(10), use_container_width=True)

elif page == "📊 Data Analysis":
    st.title("📊 Data Analysis & Dimensions")
    st.write("A summary of structural features and characteristics of the smart city traffic database.")
    
    # Visual Cards for dimensions
    dimensions_html = f"""
    <div style="display: flex; gap: 15px; margin-bottom: 25px;">
        <div style="flex: 1; background: white; padding: 24px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center;">
            <div style="font-size: 14px; color: #64748B;">Total Records (Row Count)</div>
            <div style="font-size: 32px; font-weight: 700; color: #2563EB; margin-top: 5px;">{df_raw.shape[0]:,}</div>
        </div>
        <div style="flex: 1; background: white; padding: 24px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center;">
            <div style="font-size: 14px; color: #64748B;">Features Count (Columns)</div>
            <div style="font-size: 32px; font-weight: 700; color: #10B981; margin-top: 5px;">{df_raw.shape[1]}</div>
        </div>
    </div>
    """
    st.markdown(dimensions_html, unsafe_allow_html=True)
    
    st.subheader("💡 Column Profiles & Metadata")
    cols_df = pd.DataFrame({
        "Data Type": df_raw.dtypes.astype(str),
        "Non-Null Count": df_raw.notnull().sum(),
        "Null Count": df_raw.isnull().sum(),
        "Unique Values": df_raw.nunique()
    })
    st.dataframe(cols_df, use_container_width=True)

elif page == "📈 Visualizations":
    st.title("📈 Visualizations & Insights")
    st.write("Exploratory visualizations of the relationships between traffic patterns, temperature, and atmospheric factors.")
    
    # Card 1: Traffic Distribution
    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("🚦 Traffic Volume Distribution")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.histplot(df_raw["traffic_volume"], bins=30, color="#2563EB", kde=True, ax=ax)
        ax.set_title("Traffic Volume distribution", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Traffic Volume", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Card 2: Temperature vs Traffic
    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("🌡️ Temperature vs Traffic Volume")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.scatter(df_raw["temp"], df_raw["traffic_volume"], s=0.5, color="#EF4444", alpha=0.4)
        ax.set_title("Temperature (Kelvin) vs Traffic Volume", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Temperature (Kelvin)", fontsize=10)
        ax.set_ylabel("Traffic Volume", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Card 3: Cloud Coverage vs Traffic
    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("⛅ Cloud Coverage vs Traffic Volume")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.scatter(df_raw["clouds_all"], df_raw["traffic_volume"], color="#10B981", s=0.5, alpha=0.4)
        ax.set_title("Cloud Coverage vs Traffic Volume", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Cloud Coverage (%)", fontsize=10)
        ax.set_ylabel("Vehicles", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Card 4: Heatmap
    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("🔥 Correlation Heatmap")
        numeric = df_raw.select_dtypes(include=["number"])
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "🚦 Traffic Prediction":
    st.title("🚦 Smart City Traffic Predictor")
    st.write("Input current weather conditions and temporal parameters to estimate traffic volume count.")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            temperature_c = st.number_input("🌡️ Temperature (°C) :", min_value=-20.0, max_value=50.0, value=20.0, step=1.0)
            # Offset formula: temp_kelvin = temp_c + 272.15 (Kept EXACTLY as in original backend code)
            temp = temperature_c + 272.15
            
            snow = st.slider("❄️ Snow (last in 1 hrs) :", 0.0, 20.0, 0.0, 0.1)
            selected_ui_main = st.selectbox("🌫️ Weather Main :", list(ui_to_raw_main.keys()))
            hours = st.slider("⏰ Hours :", 0, 23, 12)
            month = st.selectbox("🗓️ Month :", list(range(1, 13)), index=5)
            
        with col2:
            rain = st.slider("🌦️ Rain (last in 1 hrs) :", 0.0, 20.0, 0.0, 0.1)
            cloud = st.slider("☁️ Coverage (%) :", 0, 100, 50)
            selected_ui_desc = st.selectbox("⛅ Weather Description :", ui_desc_list)
            day = st.slider("☀️ Days :", 1, 31, 15)
            
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        submit = st.form_submit_button("🚦 Predict Traffic Volume")
        
    if submit:
        # Extract index matching alphabetical LabelEncoding fit classes
        raw_main = ui_to_raw_main[selected_ui_main]
        weather_main_idx = weather_main_categories.index(raw_main)
        
        raw_desc = ui_to_raw_desc[selected_ui_desc]
        weather_description_idx = weather_description_categories.index(raw_desc)
        
        # input_data matches order: [temp, rain_1h, snow_1h, clouds_all, weather_main, weather_description, Hours, Day, Month]
        input_data = [[temp, rain, snow, cloud, weather_main_idx, weather_description_idx, hours, day, month]]
        
        with st.spinner("🔮 Calculating prediction using Random Forest Regressor..."):
            # Suppress features names warning by wrapping input in a dataframe (which behaves identically to list input)
            input_df = pd.DataFrame(input_data, columns=x.columns)
            prediction = model.predict(input_df)[0]
            
        # Determine traffic density level
        if prediction < 2000:
            level_text = "Low"
            level_color = "#10B981" # Emerald Green
            level_icon = "🟢"
        elif prediction <= 4500:
            level_text = "Moderate"
            level_color = "#F59E0B" # Amber Accent
            level_icon = "🟡"
        else:
            level_text = "Heavy"
            level_color = "#EF4444" # Red
            level_icon = "🔴"
            
        # Professional Metric Result Display Card
        prediction_html = f"""
        <div style="background-color: #FFFFFF; border-radius: 16px; padding: 24px; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05); border: 1px solid #E2E8F0; margin-top: 25px; border-left: 6px solid {level_color};">
            <h4 style="margin: 0; color: #1E293B; font-weight: 600;">Traffic Estimation Summary</h4>
            <div style="display: flex; flex-wrap: wrap; gap: 20px; margin-top: 20px;">
                <div style="flex: 1; min-width: 200px; background: #F8FAFC; padding: 16px; border-radius: 12px; border: 1px solid #E2E8F0; text-align: center;">
                    <div style="font-size: 13px; color: #64748B; font-weight: 500;">🚗 PREDICTED TRAFFIC VOLUME</div>
                    <div style="font-size: 32px; font-weight: 700; color: #2563EB; margin-top: 5px;">{prediction:,.0f} <span style="font-size: 16px; font-weight: 500; color: #64748B;">veh/hr</span></div>
                </div>
                <div style="flex: 1; min-width: 200px; background: #F8FAFC; padding: 16px; border-radius: 12px; border: 1px solid #E2E8F0; text-align: center;">
                    <div style="font-size: 13px; color: #64748B; font-weight: 500;">DENSITY LEVEL</div>
                    <div style="font-size: 32px; font-weight: 700; color: {level_color}; margin-top: 5px;">{level_icon} {level_text}</div>
                </div>
                <div style="flex: 1; min-width: 200px; background: #F8FAFC; padding: 16px; border-radius: 12px; border: 1px solid #E2E8F0; text-align: center;">
                    <div style="font-size: 13px; color: #64748B; font-weight: 500;">MODEL ACCURACY (R²)</div>
                    <div style="font-size: 32px; font-weight: 700; color: #10B981; margin-top: 5px;">{score:.4f}</div>
                </div>
            </div>
        </div>
        """
        st.markdown(prediction_html, unsafe_allow_html=True)

elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance & Evaluation")
    st.write("A deep dive into the underlying machine learning regressor and its performance indicators.")
    
    performance_cards = f"""
    <div style="display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 30px; margin-top: 20px;">
        <div style="flex: 1; min-width: 250px; background: white; padding: 20px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px rgba(0,0,0,0.05);">
            <div style="font-size: 13px; color: #64748B;">Model Classifier Name</div>
            <div style="font-size: 22px; font-weight: 700; color: #1E293B; margin-top: 5px;">Random Forest Regressor</div>
        </div>
        <div style="flex: 1; min-width: 200px; background: white; padding: 20px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center;">
            <div style="font-size: 13px; color: #64748B;">Train / Test Split</div>
            <div style="font-size: 22px; font-weight: 700; color: #2563EB; margin-top: 5px;">80% / 20%</div>
        </div>
        <div style="flex: 1; min-width: 200px; background: white; padding: 20px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center;">
            <div style="font-size: 13px; color: #64748B;">Coefficient of Determination (R²)</div>
            <div style="font-size: 22px; font-weight: 700; color: #10B981; margin-top: 5px;">{score:.6f}</div>
        </div>
    </div>
    """
    st.markdown(performance_cards, unsafe_allow_html=True)
    
    st.subheader("📊 Feature Importance Plot")
    st.write("Understand which parameters are driving the traffic volume predictions the most.")
    
    # Calculate feature importance
    importances = model.feature_importances_
    features = x.columns
    df_imp = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values(by="Importance", ascending=True)
    
    # Plot feature importance
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = sns.color_palette("Blues_d", len(df_imp))
    ax.barh(df_imp["Feature"], df_imp["Importance"], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Relative Feature Importance Map", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance Score", fontsize=10)
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.subheader("ℹ️ Performance Summary")
    st.info(
        f"The RandomForestRegressor model contains 100 estimators (decision trees). "
        f"It was fitted on {x_train.shape[0]:,} records and validated against {x_test.shape[0]:,} testing records. "
        f"The R² value of {score:.4f} indicates that the model is highly capable of predicting traffic fluctuations based on "
        f"temporal features (Hours, Months, Days) and weather indicators."
    )

elif page == "ℹ About Project":
    st.title("ℹ About Project")
    st.write("Smart City Traffic Analytics System is designed to help municipalities optimize public transit schedules, traffic light timers, and road works planning.")
    
    st.subheader("🚀 Technology Stack")
    badges_html = """
    <div style="margin-top: 10px; margin-bottom: 25px;">
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">🐍 Python</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">🐼 Pandas</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">📊 NumPy</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">📈 Matplotlib</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">🌊 Seaborn</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">🤖 Scikit-learn</span>
        <span style="background-color: #E2E8F0; color: #1E293B; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 500; margin-right: 8px; display: inline-block; margin-bottom: 8px;">🎈 Streamlit</span>
    </div>
    """
    st.markdown(badges_html, unsafe_allow_html=True)
    
    st.subheader("👨‍💻 Developer Information")
    st.write("Created by Mohammad Tashin Ahmad. Dedicated to creating high-performance predictive analytics platforms for smart infrastructure.")
    
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.link_button("🐱 Visit GitHub Profile", "https://github.com/tashin-ahmad/Traffic-Analyser.git", use_container_width=True)
    with col2:
       st.link_button("💼 Connect on LinkedIn","https://www.linkedin.com/in/tashin-ahmad-b24040391",use_container_width=True
)
# Global Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; font-size: 12px; color: #64748B; margin-top: 20px; margin-bottom: 10px;">
        Made with ❤️ using <strong>Python</strong> | <strong>Pandas</strong> | <strong>Scikit-learn</strong> | <strong>Streamlit</strong><br>
        &copy; 2026 Mohammad Tashin Ahmad
    </div>
    """,
    unsafe_allow_html=True
)
