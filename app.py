# app.py
# ============================================
# APLIKASI STREAMLIT - UAS DATA MINING
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import model kita
import sys
sys.path.append('.')
from models.diabetes_model import load_and_preprocess_data, prepare_data, train_models, evaluate_models, plot_confusion_matrix
from models.clustering_model import load_coffee_data, prepare_clustering_data, train_kmeans, identify_quiet_zones, plot_clusters, plot_quiet_zones

# ============================================
# KONFIGURASI HALAMAN
# ============================================

st.set_page_config(
    page_title="UAS Data Mining - SIF304",
    page_icon="📊",
    layout="wide"
)

# ============================================
# SIDEBAR NAVIGASI
# ============================================

st.sidebar.title("📊 UAS Data Mining")
st.sidebar.markdown("**SIF304**")
st.sidebar.markdown("---")
st.sidebar.write("👤 **Nama:** [NAMA ANDA]")
st.sidebar.write("🆔 **NIM:** [NIM ANDA]")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Pilih Fitur",
    ["🏥 Prediksi Diabetes", "📍 Analisis Klaster Gerai Kopi"]
)

# ============================================
# CACHE - Load Data
# ============================================

@st.cache_data
def load_diabetes():
    return load_and_preprocess_data()

@st.cache_data
def load_coffee():
    return load_coffee_data()

@st.cache_resource
def train_diabetes_models():
    df = load_diabetes()
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = prepare_data(df)
    models = train_models(X_train, y_train, X_train_scaled)
    results = evaluate_models(models, X_test, y_test, X_test_scaled)
    return models, scaler, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, results

@st.cache_resource
def train_clustering_model(k=3):
    df = load_coffee()
    data_scaled, scaler = prepare_clustering_data(df)
    kmeans, clusters = train_kmeans(data_scaled, k)
    df_result, quiet_clusters, avg_count = identify_quiet_zones(df.copy(), clusters)
    return kmeans, scaler, df_result, quiet_clusters, avg_count

# ============================================
# HALAMAN 1: PREDIKSI DIABETES
# ============================================

if page == "🏥 Prediksi Diabetes":
    
    st.title("🏥 Prediksi Risiko Diabetes")
    st.markdown("""
    Aplikasi ini menggunakan **3 algoritma** untuk memprediksi risiko diabetes:
    - ✅ **KNN** (K-Nearest Neighbors)
    - ✅ **Naïve Bayesian**
    - ✅ **Decision Tree**
    
    Dataset: Pima Indians Diabetes Database (Kaggle)
    """)
    
    # Training models
    with st.spinner("Training models..."):
        models, scaler, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, results = train_diabetes_models()
    
    # ===== METRIK EVALUASI =====
    st.subheader("📊 Metrik Evaluasi Model")
    
    # Buat 3 kolom
    cols = st.columns(3)
    
    # Data untuk tabel
    table_data = []
    
    for i, (name, metrics) in enumerate(results.items()):
        with cols[i]:
            st.markdown(f"**{name}**")
            st.write(f"• Akurasi: `{metrics['accuracy']:.3f}`")
            st.write(f"• Precision: `{metrics['precision']:.3f}`")
            st.write(f"• Recall: `{metrics['recall']:.3f}`")
            st.write(f"• F1-Score: `{metrics['f1']:.3f}`")
        
        table_data.append([name, 
                          f"{metrics['accuracy']:.3f}", 
                          f"{metrics['precision']:.3f}", 
                          f"{metrics['recall']:.3f}", 
                          f"{metrics['f1']:.3f}"])
    
    # Tabel ringkasan
    st.markdown("---")
    st.write("**Ringkasan Perbandingan Model:**")
    df_metrics = pd.DataFrame(table_data, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'])
    st.dataframe(df_metrics, use_container_width=True)
    
    # ===== CONFUSION MATRIX =====
    st.subheader("📊 Confusion Matrix")
    
    selected_model = st.selectbox("Pilih Model untuk Lihat Confusion Matrix", list(models.keys()))
    
    model = models[selected_model]
    if selected_model == 'KNN':
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    
    cm = results[selected_model]['confusion_matrix']
    fig = plot_confusion_matrix(cm, selected_model)
    st.pyplot(fig)
    
    # ===== PREDIKSI PASIEN BARU =====
    st.markdown("---")
    st.subheader("🩺 Prediksi Pasien Baru")
    st.write("Masukkan data pasien di bawah ini:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input("👶 Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("🍬 Glucose (mg/dL)", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("💉 BloodPressure (mm Hg)", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("📏 SkinThickness (mm)", min_value=0, max_value=100, value=20)
    
    with col2:
        insulin = st.number_input("💊 Insulin (mu U/ml)", min_value=0, max_value=500, value=80)
        bmi = st.number_input("⚖️ BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        dpf = st.number_input("📈 DiabetesPedigreeFunction", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("🎂 Age (tahun)", min_value=1, max_value=120, value=30)
    
    model_choice = st.selectbox("Pilih Model untuk Prediksi", list(models.keys()))
    
    if st.button("🔮 Prediksi Sekarang", type="primary"):
        # Buat input
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                               insulin, bmi, dpf, age]])
        
        # Preprocess: ganti nilai 0 dengan median
        df_full = load_diabetes()
        input_df = pd.DataFrame(input_data, columns=['Pregnancies', 'Glucose', 'BloodPressure', 
                                                     'SkinThickness', 'Insulin', 'BMI', 
                                                     'DiabetesPedigreeFunction', 'Age'])
        for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
            if input_df[col].iloc[0] == 0:
                input_df[col] = df_full[col].median()
        
        # Prediksi
        if model_choice == 'KNN':
            input_scaled = scaler.transform(input_df)
            prediction = models[model_choice].predict(input_scaled)
        else:
            prediction = models[model_choice].predict(input_df)
        
        # Tampilkan hasil
        st.markdown("---")
        if prediction[0] == 1:
            st.error("🔴 **Hasil Prediksi: BERISIKO DIABETES**")
            st.write("Pasien ini diprediksi memiliki risiko diabetes. Konsultasikan dengan dokter untuk pemeriksaan lebih lanjut.")
        else:
            st.success("🟢 **Hasil Prediksi: TIDAK BERISIKO DIABETES**")
            st.write("Pasien ini diprediksi tidak memiliki risiko diabetes. Tetap jaga pola hidup sehat!")
        
        st.caption(f"Model yang digunakan: {model_choice}")

# ============================================
# HALAMAN 2: CLUSTERING GERAI KOPI
# ============================================

else:
    
    st.title("📍 Analisis Klaster Gerai Kopi")
    st.markdown("""
    Aplikasi ini menggunakan **K-Means Clustering** untuk:
    - ✅ Mengelompokkan gerai kopi berdasarkan lokasi geografis
    - ✅ Mengidentifikasi zona dengan potensi pelanggan rendah (zona sepi)
    """)
    
    # ===== PILIH JUMLAH CLUSTER =====
    st.subheader("⚙️ Pengaturan Clustering")
    
    k = st.slider("Pilih Jumlah Cluster (k)", min_value=2, max_value=8, value=3)
    
    with st.spinner(f"Training K-Means with k={k}..."):
        kmeans, scaler, df_result, quiet_clusters, avg_count = train_clustering_model(k)
    
    # ===== DATA =====
    st.subheader("📋 Data Gerai Kopi")
    st.dataframe(df_result[['latitude', 'longitude', 'cluster', 'zona_sepi']].head(10))
    
    # ===== VISUALISASI CLUSTER =====
    st.subheader("🗺️ Visualisasi Hasil Clustering")
    
    fig1 = plot_clusters(df_result, f"Clustering Gerai Kopi (k={k})")
    st.pyplot(fig1)
    
    # ===== ZONA SEPI =====
    st.subheader("🔴 Identifikasi Zona Sepi")
    
    # Info cluster
    cluster_info = df_result.groupby('cluster').agg(
        jumlah=('cluster', 'count'),
        rata_rata_lat=('latitude', 'mean'),
        rata_rata_lon=('longitude', 'mean')
    ).reset_index()
    
    st.write("**Informasi per Cluster:**")
    st.dataframe(cluster_info)
    
    st.write(f"**Rata-rata gerai per cluster:** {avg_count:.1f}")
    st.write(f"**Cluster yang dikategorikan Zona Sepi:** {quiet_clusters}")
    
    # Visualisasi zona sepi
    fig2 = plot_quiet_zones(df_result)
    st.pyplot(fig2)
    
    # ===== PREDIKSI LOKASI BARU =====
    st.markdown("---")
    st.subheader("📍 Prediksi Klaster untuk Lokasi Baru")
    
    col1, col2 = st.columns(2)
    with col1:
        new_lat = st.number_input("Latitude", value=float(df_result['latitude'].mean()), format="%.6f")
    with col2:
        new_lon = st.number_input("Longitude", value=float(df_result['longitude'].mean()), format="%.6f")
    
    if st.button("🔍 Prediksi Klaster", type="primary"):
        new_coord = np.array([[new_lat, new_lon]])
        new_coord_scaled = scaler.transform(new_coord)
        cluster_pred = kmeans.predict(new_coord_scaled)[0]
        is_sepi = cluster_pred in quiet_clusters
        
        st.markdown("---")
        st.write(f"**📍 Lokasi masuk Cluster {cluster_pred}**")
        
        if is_sepi:
            st.warning("⚠️ **Zona Sepi** - Potensi pelanggan rendah")
            st.write("Lokasi ini berada di area dengan kepadatan gerai kopi rendah.")
        else:
            st.success("✅ **Zona Ramai** - Potensi pelanggan tinggi")
            st.write("Lokasi ini berada di area dengan kepadatan gerai kopi tinggi.")