import streamlit as st
import pandas as pd
import numpy as np
import joblib
import altair as alt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_squared_error, mean_absolute_error, r2_score, precision_score, recall_score
import io 
from datetime import date

# --- 1. Define Constants ---

# Features used for prediction
RAW_FEATURES_COLS = ['Soil_EC_mS/cm', 'Soil_Salinity_mg/L', 'Soil_Moisture_%', 
                     'Soil_Temperature_°C', 'Soil_pH', 'Farm_Area']
# Target variable for Classification
CLASSIFICATION_TARGET_COL = 'Fertility_Level' 
# Columns needed for recommendation context and secondary metrics
NUTRIENT_COLS = ['Soil_N_content_mg/kg', 'Soil_P_content_mg/kg', 'Soil_K_content_mg/kg']


# --- 2. Training and Evaluation Function (Classification & Regression) ---
@st.cache_data
def train_and_evaluate_model(df):
    """Loads, preprocesses, trains Classification and Regression models, and calculates metrics."""
    try:
        # --- 1. INITIAL CLEANING AND FEATURE ENGINEERING ---
        df.columns = df.columns.str.strip() 

        # Time Series Feature Engineering
        if 'Timestamp' not in df.columns:
            raise KeyError("Timestamp column is missing.")
            
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='mixed', errors='coerce') 
        df = df.dropna(subset=['Timestamp'])
        
        df['Month'] = df['Timestamp'].dt.month
        df['DayOfYear'] = df['Timestamp'].dt.dayofyear
        
        # 2. Data Preparation: Define Final Features and Targets
        required_cols = RAW_FEATURES_COLS + NUTRIENT_COLS + [CLASSIFICATION_TARGET_COL]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing required columns in dataset: {missing_cols}")
            
        # --- FIX: Explicitly define numeric features to exclude Farm_Area from averaging ---
        numeric_only_features = [col for col in RAW_FEATURES_COLS if col != 'Farm_Area']
        categorical_feature = 'Farm_Area'
        time_features = ['Month', 'DayOfYear']

        # X_base contains all features before final encoding
        X_base = df[numeric_only_features + time_features + [categorical_feature]].copy()
        
        y_cls = df[CLASSIFICATION_TARGET_COL].copy() # Classification Target
        y_reg = df[NUTRIENT_COLS].copy() # Regression Target

        # One-Hot Encoding
        X = pd.get_dummies(X_base, columns=[categorical_feature], drop_first=True)
        X_cols = X.columns.tolist() 

        # --- Splitting Data ---
        X_train, X_test, y_cls_train, y_cls_test = train_test_split(X, y_cls, test_size=0.2, random_state=42)
        y_reg_train = y_reg.loc[X_train.index]
        y_reg_test = y_reg.loc[X_test.index]

        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_cols, index=X_train.index)

        # --- Calculate Feature Averages for Simplified Prediction UI (Averages) ---
        # NOTE: Using only numeric_only_features for mean() calculations to avoid the TypeError
        ui_feature_averages = df[numeric_only_features].mean().to_dict()
        feature_area_averages = df.groupby('Farm_Area')[numeric_only_features].mean().to_dict('index')

        # 3. Model Training
        # Classification Model (Primary Task)
        cls_model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1, class_weight='balanced')
        cls_model.fit(X_train_scaled_df, y_cls_train)
        
        # Regression Model (For Dashboard Metrics ONLY)
        reg_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        reg_model.fit(X_train_scaled, y_reg_train.values)
        
        # 4. Evaluation & Metrics
        y_pred_cls = cls_model.predict(X_test_scaled)
        y_pred_reg = reg_model.predict(X_test_scaled)
        
        # Classification Metrics
        labels = sorted(y_cls.unique(), key=lambda x: {'Low': 0, 'Medium': 1, 'High': 2}.get(x, 3))
        acc = accuracy_score(y_cls_test, y_pred_cls)
        f1_macro = f1_score(y_cls_test, y_pred_cls, average='macro', zero_division=0)
        precision_w = precision_score(y_cls_test, y_pred_cls, average='weighted', zero_division=0)
        recall_w = recall_score(y_cls_test, y_pred_cls, average='weighted', zero_division=0)
        cm = confusion_matrix(y_cls_test, y_pred_cls, labels=labels)
        
        # Regression Metrics
        y_test_reg_np = y_reg_test.values 
        mse = mean_squared_error(y_test_reg_np, y_pred_reg)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_reg_np, y_pred_reg)
        r2_score_avg = r2_score(y_test_reg_np, y_pred_reg, multioutput='uniform_average')
        
        # Cross-Validation Score
        cv_scores = cross_val_score(cls_model, X, y_cls, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='accuracy', n_jobs=-1)
        
        # Class Statistics (Thresholds)
        class_stats = df.groupby(CLASSIFICATION_TARGET_COL)[NUTRIENT_COLS].mean().reset_index()
        class_stats_dict = class_stats.set_index(CLASSIFICATION_TARGET_COL).to_dict('index')

        # Feature Importance
        feature_importance = pd.Series(cls_model.feature_importances_, index=X_cols).sort_values(ascending=False).to_dict()

        # 5. Generate dashboard data
        dashboard_data = {
            'accuracy': f"{acc * 100:.2f}%",
            'precision': f"{precision_w:.3f}",
            'recall': f"{recall_w:.3f}",
            'f1_score': f"{f1_macro:.3f}", 
            'confusion_matrix': cm.tolist(),
            'cm_labels': labels,
            'class_statistics': class_stats_dict,
            'importance': feature_importance,
            'model_name': 'Random Forest Classifier (Fertility Level)',
            'regression_metrics': {
                'R2_Score': f"{r2_score_avg:.3f}",
                'MSE': f"{mse:.3f}",
                'RMSE': f"{rmse:.3f}",
                'MAE': f"{mae:.3f}",
            },
            'cv_scores': f"{np.mean(cv_scores):.3f} (±{np.std(cv_scores):.3f})",
            'ui_feature_averages': ui_feature_averages,
            'feature_area_averages': feature_area_averages
        }
        
        return cls_model, scaler, X_cols, dashboard_data

    except KeyError as ke:
        st.error(f"Training Failed: Missing required column(s) in the dataset. Details: {ke}. Please ensure the CSV contains all required features and targets.")
        return None, None, None, None
    except Exception as e:
        # Catch generic error and provide traceback for debugging
        import traceback
        st.error(f"Error during model training. Details: {e}")
        st.code(traceback.format_exc())
        return None, None, None, None


# --- 3. Nutrient Management Recommendation Function (Classification) ---
def get_recommendation_classification(predicted_class, class_stats_dict):
    """Provides recommendation based on predicted fertility class and learned thresholds."""
    
    st.subheader(f"Predicted Fertility Level: {predicted_class}")
    
    if predicted_class in class_stats_dict:
        stats = class_stats_dict[predicted_class]
        
        if predicted_class == 'High':
            st.success("✨ Excellent Fertility! Maintain current management practices.")
            st.markdown(f"""
                This level corresponds to high nutrient availability:
                * **Nitrogen (N):** $\\approx {stats['Soil_N_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Phosphorus (P):** $\\approx {stats['Soil_P_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Potassium (K):** $\\approx {stats['Soil_K_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
            """)
        elif predicted_class == 'Medium':
            st.warning("🔶 Moderate Fertility. Minor nutrient adjustments may be beneficial.")
            st.markdown(f"""
                This level suggests adequate nutrients but requires monitoring:
                * **Nitrogen (N):** $\\approx {stats['Soil_N_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Phosphorus (P):** $\\approx {stats['Soil_P_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Potassium (K):** $\\approx {stats['Soil_K_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
            """)
        elif predicted_class == 'Low':
            st.error("🛑 Low Fertility Detected! Immediate intervention required.")
            st.markdown(f"""
                This level indicates severe nutrient deficiency:
                * **Nitrogen (N):** $\\approx {stats['Soil_N_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Phosphorus (P):** $\\approx {stats['Soil_P_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                * **Potassium (K):** $\\approx {stats['Soil_K_content_mg/kg']:.0f}\\,\\text{{mg/kg}}$
                
                **Action:** Calculate specific fertilizer requirements to boost levels towards the Medium range.
            """)
    else:
        st.info("Fertility class statistics not available for this prediction.")


# --- 4. Streamlit App Initialization ---
st.set_page_config(page_title="Soil Fertility & Nutrient Management System", layout="wide")
st.sidebar.title("System Navigation")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state['model'], st.session_state['scaler'], st.session_state['feature_names'], st.session_state['dashboard_data'] = None, None, None, None
    try:
        # Load the user's new file as the default starting dataset
        DEFAULT_DATA_FILE = "soil_nutrients_synthetic_1500.csv"
        df_default = pd.read_csv(DEFAULT_DATA_FILE, encoding='latin-1')
        st.session_state['df'] = df_default
        
        # Train the default model
        model, scaler, feature_names, dashboard_data = train_and_evaluate_model(df_default.copy())
        
        st.session_state['model'] = model
        st.session_state['scaler'] = scaler
        st.session_state['feature_names'] = feature_names
        st.session_state['dashboard_data'] = dashboard_data

    except Exception:
        # If default load or initial training fails
        st.session_state['df'] = None
        st.session_state['model'], st.session_state['scaler'], st.session_state['feature_names'], st.session_state['dashboard_data'] = None, None, None, None
        
if 'model' not in st.session_state:
    st.session_state['model'] = None


# --- 5. Custom Navigation Flow ---

page = st.sidebar.radio("Go to:", ["1. Data Upload & Training", "2. Prediction & Management", "3. Dashboard & Download"])

st.sidebar.markdown("---")

# ----------------------------------------------------------------------
# PAGE 1: Data Upload and Training
# ----------------------------------------------------------------------
if page == "1. Data Upload & Training":
    st.title("1. 📤 Data Upload and Model Training")
    st.markdown("""
        Upload your integrated soil and climate data in CSV format to train a new **Soil Fertility Classification** model. 
        
        **Required Columns:**
        * **Features:** `Soil_EC_mS/cm`, `Soil_Salinity_mg/L`, `Soil_Moisture_%`, `Soil_Temperature_°C`, `Soil_pH`, `Farm_Area`
        * **Time-Series:** `Timestamp` (format: DD/MM/YYYY)
        * **Targets/Thresholds:** `Soil_N_content_mg/kg`, `Soil_P_content_mg/kg`, `Soil_K_content_mg/kg`, **`Fertility_Level`**
    """)

    uploaded_file = st.file_uploader("Upload your CSV dataset:", type="csv")
    
    if uploaded_file is not None:
        try:
            df_uploaded = pd.read_csv(uploaded_file, encoding='latin-1')
            st.session_state['df'] = df_uploaded
            st.success("Dataset uploaded successfully! Click the button below to train the model.")
            st.dataframe(df_uploaded.head(), use_container_width=True)
            
            st.markdown("---")
            if st.button("▶️ RUN: Train Prediction Model"):
                with st.spinner('Training Random Forest Classifier and calculating metrics...'):
                    st.cache_data.clear() 
                    
                    model, scaler, feature_names, dashboard_data = train_and_evaluate_model(st.session_state['df'].copy())
                    
                    if model is not None:
                        st.session_state['model'] = model
                        st.session_state['scaler'] = scaler
                        st.session_state['feature_names'] = feature_names
                        st.session_state['dashboard_data'] = dashboard_data
                        
                        st.balloons()
                        st.success("Model training and evaluation complete! **New Accuracy: {0}**".format(dashboard_data['accuracy']))
                        st.markdown("Proceed to **2. Prediction & Management** to test the new model.")
                        
        except Exception as e:
            st.error(f"Error reading the uploaded file. Ensure correct encoding ('latin-1') and formatting. Error: {e}")

# ----------------------------------------------------------------------
# PAGE 2: Prediction and Management
# ----------------------------------------------------------------------
elif page == "2. Prediction & Management":
    st.title("2. 🧪 Prediction & Nutrient Management")
    
    if st.session_state['model'] is None:
        st.warning("No model is currently loaded. Please go to **1. Data Upload & Training** to upload a dataset and train a model.")
    else:
        st.markdown(f"**Current Model:** {st.session_state['dashboard_data']['model_name']} (Trained on the last uploaded dataset).")
        st.markdown("---")

        col_date, col_location = st.columns(2)
        
        # Retrieve averages for simplified UI input population
        dashboard_data = st.session_state['dashboard_data']
        ui_feature_averages = dashboard_data['ui_feature_averages']
        feature_area_averages = dashboard_data['feature_area_averages']

        with col_date:
            st.subheader("Time Parameters (Input)")
            # --- Calendar Date Picker ---
            selected_date = st.date_input("Select Date for Prediction", date.today(), key='date_input')
            month = selected_date.month
            dayofyear = selected_date.timetuple().tm_yday
            st.caption(f"Time-Series: Month {month}, Day of Year {dayofyear}")
            
        with col_location:
            st.subheader("Location (Input)")
            farm_area = st.selectbox('Select Farm Area', ('East', 'West', 'South', 'North'), key='area_select')
            
            st.markdown("---")
            predict_button = st.button('▶️ RUN: Prediction & Recommendation', use_container_width=True)
            
            # Display what the model is using as base inputs
            input_features_area = feature_area_averages.get(farm_area)
            input_values = {}
            for key in ui_feature_averages:
                input_values[key] = input_features_area.get(key) if input_features_area else ui_feature_averages[key]
            
            st.markdown("---")
            st.caption("**Base Inputs Loaded for Prediction (from Training Data Averages):**")
            st.code(f"pH: {input_values.get('Soil_pH', 0):.2f}, Temp: {input_values.get('Soil_Temperature_°C', 0):.1f}°C, EC: {input_values.get('Soil_EC_mS/cm', 0):.0f}")

        if predict_button:
            model = st.session_state['model']
            scaler = st.session_state['scaler']
            feature_names = st.session_state['feature_names']
            class_stats_dict = dashboard_data['class_statistics']

            # 1. Prepare input data 
            # Construct the input dictionary using loaded averages and user selected time/area
            input_data_dict = {
                'Soil_EC_mS/cm': input_values['Soil_EC_mS/cm'], 
                'Soil_Salinity_mg/L': input_values['Soil_Salinity_mg/L'], 
                'Soil_Moisture_%': input_values['Soil_Moisture_%'], 
                'Soil_Temperature_°C': input_values['Soil_Temperature_°C'], 
                'Soil_pH': input_values['Soil_pH'], 
                'Month': month, 
                'DayOfYear': dayofyear,
                'Farm_Area_North': 1 if farm_area == 'North' else 0,
                'Farm_Area_South': 1 if farm_area == 'South' else 0,
                'Farm_Area_West': 1 if farm_area == 'West' else 0
            }

            final_input_list = [input_data_dict.get(col, 0) for col in feature_names]
            input_df = pd.DataFrame([final_input_list], columns=feature_names)
            
            # 2. Scale the input data
            scaled_input = scaler.transform(input_df)
            
            # 3. Get the prediction (Fertility Level)
            predicted_class = model.predict(scaled_input)[0]

            st.divider()
            st.header("🔬 Prediction Result and Management Strategy")
            
            # 4. Display Classification Result and Recommendation
            get_recommendation_classification(predicted_class, class_stats_dict)


# ----------------------------------------------------------------------
# PAGE 3: Dashboard and Download
# ----------------------------------------------------------------------
elif page == "3. Dashboard & Download":
    st.title("3. 📊 Model Performance Dashboard")
    
    if st.session_state['model'] is None:
        st.warning("No model performance data is available. Please go to **1. Data Upload & Training** to train a model first.")
        st.stop()
        
    dashboard_data = st.session_state['dashboard_data']
    
    st.subheader(f"Model Used: {dashboard_data['model_name']}")
    
    st.markdown("---")

    # --- 1. CORE CLASSIFICATION AND REGRESSION METRICS (STYLIZED CARDS) ---
    st.header("1. Core Performance Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Accuracy Metric Card
        st.markdown(
            f"""
            <div style='background-color: #e6f7ff; padding: 15px; border-radius: 10px; border-left: 5px solid #1890ff;'>
                <h4 style='margin: 0; color: #1890ff;'>Classification Accuracy</h4>
                <h2 style='margin: 5px 0 0 0; color: #1890ff;'>{dashboard_data['accuracy']}</h2>
                <p style='margin: 0; font-size: 12px; color: #595959;'>Overall Correctness</p>
            </div>
            """, unsafe_allow_html=True
        )

    with col2:
        # R2 Score Metric Card
        st.markdown(
            f"""
            <div style='background-color: #fff1b8; padding: 15px; border-radius: 10px; border-left: 5px solid #faad14;'>
                <h4 style='margin: 0; color: #faad14;'>Avg. R² Score (Nutrient Reg.)</h4>
                <h2 style='margin: 5px 0 0 0; color: #faad14;'>{dashboard_data['regression_metrics']['R2_Score']}</h2>
                <p style='margin: 0; font-size: 12px; color: #595959;'>Feature Predictive Power</p>
            </div>
            """, unsafe_allow_html=True
        )

    with col3:
        # Cross-Validation Metric Card
        st.markdown(
            f"""
            <div style='background-color: #f6ffed; padding: 15px; border-radius: 10px; border-left: 5px solid #52c41a;'>
                <h4 style='margin: 0; color: #52c41a;'>Cross-Validation Score</h4>
                <h2 style='margin: 5px 0 0 0; color: #52c41a;'>{dashboard_data['cv_scores']}</h2>
                <p style='margin: 0; font-size: 12px; color: #595959;'>Generalization Check (5-Fold)</p>
            </div>
            """, unsafe_allow_html=True
        )
    
    st.markdown("---")

    # --- 2. FEATURE IMPORTANCE VISUALIZATION ---
    st.header("2. Feature Importance Analysis 🌲")
    st.markdown("The importance chart identifies which **Integrated Features** drive the model's prediction of soil fertility.")

    importance_df = pd.DataFrame(
        dashboard_data['importance'].items(), 
        columns=['Feature', 'Importance']
    )
    importance_df['Feature'] = importance_df['Feature'].str.replace('_', ' ').str.replace('Farm Area', 'Area').str.title()
    
    # Create Altair Bar Chart
    chart = alt.Chart(importance_df).mark_bar().encode(
        x=alt.X('Importance', title='Normalized Importance Score'),
        y=alt.Y('Feature', sort='-x', title='Integrated Feature'),
        tooltip=['Feature', alt.Tooltip('Importance', format='.3f')],
        color=alt.value("#52c41a") # Green color for the bars
    ).properties(
        title='Random Forest Feature Contribution'
    ).interactive() # Make the chart zoomable/pannable
    
    st.altair_chart(chart, use_container_width=True)

    st.markdown("---")

    # --- 3. DETAILED CLASSIFICATION METRICS (Precision/Recall/F1) ---
    st.header("3. Detailed Classification Performance")
    col_p, col_r, col_f = st.columns(3)
    
    with col_p:
        st.metric("Precision (Weighted)", dashboard_data['precision'], help="Ability to avoid false positives.")
    with col_r:
        st.metric("Recall (Weighted)", dashboard_data['recall'], help="Ability to find all true positives.")
    with col_f:
        st.metric("Macro F1 Score", dashboard_data['f1_score'], help="Balanced measure, essential for multi-class classification.")

    # --- 4. CONFUSION MATRIX ---
    st.subheader("Confusion Matrix")
    st.markdown("The matrix shows where the model made errors on the test data.")
    
    cm_labels = dashboard_data['cm_labels']
    cm_array = np.array(dashboard_data['confusion_matrix'])
    cm_df = pd.DataFrame(cm_array, columns=[f'Predicted {l}' for l in cm_labels], index=[f'Actual {l}' for l in cm_labels])
    
    st.dataframe(cm_df, use_container_width=True)
    st.caption("High numbers on the main diagonal indicate accurate predictions.")


    st.markdown("---")

    # --- 5. REGRESSION ERROR METRICS (MSE, RMSE, MAE) ---
    st.header("4. Regression Error Metrics")
    st.caption("Validation of underlying nutrient concentration prediction errors.")
    
    reg_metrics = dashboard_data['regression_metrics']
    col_mse, col_rmse, col_mae = st.columns(3)
    with col_mse:
        st.metric("Mean Squared Error (MSE)", reg_metrics['MSE'])
    with col_rmse:
        st.metric("Root Mean Squared Error (RMSE)", reg_metrics['RMSE'])
    with col_mae:
        st.metric("Mean Absolute Error (MAE)", reg_metrics['MAE'])


    st.header("5. Download Model Information")
    
    # Function to create an in-memory byte buffer for download
    def get_joblib_bytes(data):
        buffer = io.BytesIO()
        joblib.dump(data, buffer)
        buffer.seek(0)
        return buffer.getvalue()

    model_bytes = get_joblib_bytes(st.session_state['model'])
    dashboard_bytes = get_joblib_bytes(st.session_state['dashboard_data'])

    st.download_button(
        label="Download Trained Model (.pkl)",
        data=model_bytes,
        file_name='trained_rf_classifier.pkl',
        mime='application/octet-stream',
        use_container_width=True
    )
    
    st.download_button(
        label="Download Dashboard Data (.pkl)",
        data=dashboard_bytes,
        file_name='evaluation_dashboard_data.pkl',
        mime='application/octet-stream',
        use_container_width=True
    )