"""
Telecom Anomaly Detection Web Application
Deployed with Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import io

# Page configuration
st.set_page_config(
    page_title="Telecom Anomaly Detection",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    h1 {
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model and scaler"""
    try:
        model = joblib.load('best_model_IsolationForest.joblib')
        scaler = joblib.load('scaler.joblib')
        with open('model_metadata.json', 'r') as f:
            import json
            metadata = json.load(f)
        return model, scaler, metadata
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

def preprocess_data(df):
    """Preprocess the uploaded data"""
    try:
        # Convert call_date to datetime
        df['call_date'] = pd.to_datetime(df['call_date'])
        
        # Extract temporal features
        df['hour'] = df['call_date'].dt.hour
        df['dayofweek'] = df['call_date'].dt.dayofweek
        df['month'] = df['call_date'].dt.month
        
        # Encode call_direction
        call_direction_map = {'I': 0, 'B': 0, 'O': 2}
        df['call_direction_enc'] = df['call_direction'].map(call_direction_map)
        
        return df
    except Exception as e:
        st.error(f"Error preprocessing data: {str(e)}")
        return None

def make_predictions(df, model, scaler):
    """Make anomaly predictions"""
    try:
        # Select features
        features = ['duration', 'charge', 'hour', 'dayofweek', 'month', 'call_direction_enc']
        X = df[features]
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Make predictions
        predictions = model.predict(X_scaled)
        
        # Convert predictions to 0/1 (IsolationForest returns -1 for anomalies, 1 for normal)
        df['Anomaly_Flag'] = (predictions == -1).astype(int)
        df['Is_Anomaly'] = df['Anomaly_Flag'].map({0: 'No', 1: 'Yes'})
        
        # Get anomaly scores
        df['Anomaly_Score'] = model.decision_function(X_scaled)
        
        return df
    except Exception as e:
        st.error(f"Error making predictions: {str(e)}")
        return None

def create_visualizations(df):
    """Create visualizations for the results"""
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    total_records = len(df)
    anomalies = df['Anomaly_Flag'].sum()
    normal = total_records - anomalies
    anomaly_rate = (anomalies / total_records * 100) if total_records > 0 else 0
    
    with col1:
        st.metric("Total Records", f"{total_records:,}")
    with col2:
        st.metric("Anomalies Detected", f"{anomalies:,}", 
                 delta=f"{anomaly_rate:.2f}%", delta_color="inverse")
    with col3:
        st.metric("Normal Records", f"{normal:,}")
    with col4:
        avg_anomaly_charge = df[df['Anomaly_Flag']==1]['charge'].mean() if anomalies > 0 else 0
        st.metric("Avg Anomaly Charge", f"₦{avg_anomaly_charge:,.2f}")
    
    # Visualizations
    st.markdown("---")
    
    # Create two columns for charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Pie chart
        st.subheader("Anomaly Distribution")
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        sizes = [normal, anomalies]
        colors = ['#90EE90', '#FF6B6B']
        explode = (0, 0.1)
        ax1.pie(sizes, explode=explode, labels=['Normal', 'Anomaly'], colors=colors,
                autopct='%1.1f%%', shadow=True, startangle=90, textprops={'fontsize': 12})
        ax1.set_title('Anomaly vs Normal Distribution', fontsize=14, fontweight='bold')
        st.pyplot(fig1)
        plt.close()
    
    with col2:
        # Bar chart
        st.subheader("Anomaly Detection Results")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        categories = ['Normal', 'Anomaly']
        values = [normal, anomalies]
        bars = ax2.bar(categories, values, color=['#90EE90', '#FF6B6B'], alpha=0.7)
        ax2.set_ylabel('Number of Records', fontsize=12, fontweight='bold')
        ax2.set_title('Record Count by Category', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=11)
        st.pyplot(fig2)
        plt.close()
    
    # Duration vs Charge scatter plot
    if anomalies > 0:
        st.subheader("Duration vs Charge Analysis")
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        
        # Plot normal points
        normal_data = df[df['Anomaly_Flag'] == 0]
        ax3.scatter(normal_data['duration'], normal_data['charge'],
                   c='green', alpha=0.5, s=30, label='Normal', edgecolors='none')
        
        # Plot anomaly points
        anomaly_data = df[df['Anomaly_Flag'] == 1]
        ax3.scatter(anomaly_data['duration'], anomaly_data['charge'],
                   c='red', alpha=0.8, s=100, marker='x', label='Anomaly', linewidths=2)
        
        ax3.set_xlabel('Duration (seconds)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Charge (₦)', fontsize=12, fontweight='bold')
        ax3.set_title('Anomalies vs Normal: Duration vs Charge', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
        st.pyplot(fig3)
        plt.close()

def main():
    # Header
    st.title("📞 Telecom Anomaly Detection System")
    st.markdown("**Detect unusual calling patterns in telecommunication data using Machine Learning**")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 About")
        st.markdown("""
        This application uses an **Isolation Forest** model to detect anomalies in telecom call data.
        
        **Model Performance:**
        - F1-Score: 0.8172
        - Precision: 0.6908
        - Recall: 1.0000
        
        **Features Used:**
        - Call Duration
        - Call Charge
        - Hour of Day
        - Day of Week
        - Month
        - Call Direction
        """)
        
        st.markdown("---")
        st.header("📊 How to Use")
        st.markdown("""
        1. Upload a CSV file with telecom data
        2. View automatic anomaly detection results
        3. Download predictions
        4. Analyze visualizations
        """)
        
        st.markdown("---")
        st.info("💡 **Tip:** Sample file format should include: call_date, duration, charge, call_direction")
    
    # Load model
    with st.spinner("Loading model..."):
        model, scaler, metadata = load_model()
    
    if model is None:
        st.error("⚠️ Failed to load model. Please ensure model files are in the correct directory.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # File upload section
    st.header("📁 Upload Your Data")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file containing telecom call records"
    )
    
    # Sample data info
    with st.expander("ℹ️ Required CSV Format"):
        st.markdown("""
        Your CSV file should contain the following columns:
        - `call_date`: Date and time of the call (format: YYYY-MM-DD HH:MM:SS)
        - `duration`: Call duration in seconds
        - `charge`: Call charge amount
        - `call_direction`: Call direction (I: Incoming, B: Both, O: Outgoing)
        - Optional: `city`, `a_party_id`, `b_party_id`, etc.
        """)
        
        # Show sample data
        sample_data = pd.DataFrame({
            'call_date': ['2025-06-15 10:30:00', '2025-06-15 14:20:00'],
            'duration': [150, 8500],
            'charge': [500, 125000],
            'call_direction': ['O', 'B'],
            'city': ['LAGOS', 'ABUJA']
        })
        st.dataframe(sample_data)
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! {len(df):,} records found.")
            
            # Show data preview
            with st.expander("👁️ Preview Uploaded Data (First 10 rows)"):
                st.dataframe(df.head(10))
            
            # Preprocess data
            with st.spinner("Preprocessing data..."):
                df = preprocess_data(df)
            
            if df is None:
                return
            
            # Make predictions
            with st.spinner("Detecting anomalies..."):
                df = make_predictions(df, model, scaler)
            
            if df is None:
                return
            
            st.success("✅ Anomaly detection complete!")
            
            # Display results
            st.markdown("---")
            st.header("📊 Detection Results")
            
            # Create visualizations
            create_visualizations(df)
            
            # Show detailed results
            st.markdown("---")
            st.header("📋 Detailed Results")
            
            # Filter options
            col1, col2 = st.columns(2)
            with col1:
                show_filter = st.selectbox(
                    "Show records:",
                    ["All Records", "Anomalies Only", "Normal Only"]
                )
            with col2:
                sort_by = st.selectbox(
                    "Sort by:",
                    ["Anomaly Score (Descending)", "Charge (Descending)", "Duration (Descending)", "Date"]
                )
            
            # Apply filters
            if show_filter == "Anomalies Only":
                display_df = df[df['Anomaly_Flag'] == 1].copy()
            elif show_filter == "Normal Only":
                display_df = df[df['Anomaly_Flag'] == 0].copy()
            else:
                display_df = df.copy()
            
            # Apply sorting
            if sort_by == "Anomaly Score (Descending)":
                display_df = display_df.sort_values('Anomaly_Score', ascending=True)
            elif sort_by == "Charge (Descending)":
                display_df = display_df.sort_values('charge', ascending=False)
            elif sort_by == "Duration (Descending)":
                display_df = display_df.sort_values('duration', ascending=False)
            else:
                display_df = display_df.sort_values('call_date')
            
            # Select columns to display
            display_cols = ['call_date', 'duration', 'charge', 'call_direction', 
                          'Is_Anomaly', 'Anomaly_Score']
            if 'city' in display_df.columns:
                display_cols.insert(4, 'city')
            
            available_cols = [col for col in display_cols if col in display_df.columns]
            
            st.dataframe(
                display_df[available_cols].head(100),
                use_container_width=True,
                hide_index=True
            )
            
            if len(display_df) > 100:
                st.info(f"ℹ️ Showing first 100 of {len(display_df):,} records. Download full results below.")
            
            # Download section
            st.markdown("---")
            st.header("💾 Download Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Download full results
                csv_full = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download All Predictions",
                    data=csv_full,
                    file_name=f"anomaly_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    help="Download complete dataset with predictions"
                )
            
            with col2:
                # Download anomalies only
                anomalies_df = df[df['Anomaly_Flag'] == 1]
                if len(anomalies_df) > 0:
                    csv_anomalies = anomalies_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Anomalies Only",
                        data=csv_anomalies,
                        file_name=f"anomalies_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        help="Download only anomalous records"
                    )
                else:
                    st.info("No anomalies detected in the dataset")
            
            # Statistics summary
            st.markdown("---")
            st.header("📈 Summary Statistics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Normal Records")
                normal_records = df[df['Anomaly_Flag'] == 0]
                if len(normal_records) > 0:
                    st.write(f"**Count:** {len(normal_records):,}")
                    st.write(f"**Avg Duration:** {normal_records['duration'].mean():.2f} seconds")
                    st.write(f"**Avg Charge:** ₦{normal_records['charge'].mean():,.2f}")
                    st.write(f"**Total Charge:** ₦{normal_records['charge'].sum():,.2f}")
                else:
                    st.write("No normal records found")
            
            with col2:
                st.subheader("Anomalous Records")
                anomaly_records = df[df['Anomaly_Flag'] == 1]
                if len(anomaly_records) > 0:
                    st.write(f"**Count:** {len(anomaly_records):,}")
                    st.write(f"**Avg Duration:** {anomaly_records['duration'].mean():.2f} seconds")
                    st.write(f"**Avg Charge:** ₦{anomaly_records['charge'].mean():,.2f}")
                    st.write(f"**Total Charge:** ₦{anomaly_records['charge'].sum():,.2f}")
                else:
                    st.write("No anomalies detected")
            
        except Exception as e:
            st.error(f"⚠️ Error processing file: {str(e)}")
            st.info("Please ensure your CSV file has the correct format and required columns.")
    
    else:
        # Show instructions when no file is uploaded
        st.info("👆 Please upload a CSV file to begin anomaly detection")
        
        # Show example
        st.markdown("---")
        st.header("🎯 Example Use Case")
        st.markdown("""
        This system can detect various types of anomalies:
        
        - 🔴 **Unusually long call durations**
        - 🔴 **Abnormally high charges**
        - 🔴 **Suspicious calling patterns**
        - 🔴 **Potential fraudulent activity**
        - 🔴 **Network issues**
        
        The model has been trained on historical 2024 data and achieved:
        - **81.72%** F1-Score
        - **100%** Recall (catches all anomalies)
        - **69.08%** Precision
        """)

if __name__ == "__main__":
    main()
