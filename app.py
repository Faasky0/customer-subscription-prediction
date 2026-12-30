import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).resolve().parent

TEMA = """[theme]
base = "light"
primaryColor = "#1F4E79"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F2F4F7"
textColor = "#1F2933"
"""
berkas = Path.cwd() / ".streamlit" / "config.toml"
tema_baru = not berkas.exists() or berkas.read_text(encoding="utf-8") != TEMA
if tema_baru:
    berkas.parent.mkdir(exist_ok=True)
    berkas.write_text(TEMA, encoding="utf-8")
st.set_page_config(page_title="Prediksi Status Langganan", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
.stApp input, .stApp button, .stApp [data-baseweb="select"],
[data-baseweb="popover"] li, [data-baseweb="popover"] li div {
    font-family: 'Poppins', sans-serif !important;
}
</style>
""", unsafe_allow_html=True)

if tema_baru:
    st.info("Tema baru disimpan. Matikan Streamlit (Ctrl+C), lalu jalankan lagi.")

# Urutan isian mengikuti cara orang mengenali pelanggan: profil dulu, lalu riwayat belanja.
PROFIL = {
    "age": "Usia",
    "gender": "Jenis kelamin",
    "location": "Kota",
    "frequency": "Frekuensi belanja",
}
RIWAYAT = {
    "n_transactions": "Jumlah transaksi",
    "previous_purchases": "Pembelian sebelumnya",
    "avg_amount": "Rata-rata nilai belanja (₹)",
    "avg_quantity": "Rata-rata jumlah barang",
    "avg_discount": "Rata-rata diskon (%)",
    "online_rate": "Proporsi belanja online (0–1)",
    "fav_category": "Kategori favorit",
    "fav_payment": "Pembayaran favorit",
}
BULAT = {"age", "previous_purchases", "n_transactions"}


@st.cache_resource
def load():
    model = joblib.load(BASE / "model.joblib")
    meta = json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))
    return model, meta


st.title("Prediksi status langganan")
st.write("Isi data pelanggan untuk melihat klasifikasi dari model.")

try:
    model, meta = load()
except FileNotFoundError:
    st.error("model.joblib atau metadata.json tidak ditemukan. Simpan keduanya di folder yang sama dengan app.py.")
    st.stop()

if list(getattr(model, "feature_names_in_", [])) != meta["columns"]:
    st.error("model.joblib dan metadata.json tidak cocok. Gunakan keduanya dari satu proses pelatihan.")
    st.stop()

if meta.get("sklearn_version") != sklearn.__version__:
    st.warning(f"Versi scikit-learn berbeda (model {meta.get('sklearn_version')}, aplikasi {sklearn.__version__}).")

if not meta["usable"]:
    st.warning(f"{meta['conclusion']} Gunakan hanya untuk demonstrasi akademik.")


def isian(labels, values):
    names = [n for n in labels if n in meta["columns"]]
    cols = st.columns(2)
    for i, name in enumerate(names):
        with cols[i % 2]:
            if name in meta["categories"]:
                values[name] = st.selectbox(labels[name], meta["categories"][name])
            else:
                low, mid, high = meta["numeric"][name]
                cast = int if name in BULAT else float
                values[name] = st.number_input(labels[name], min_value=cast(low),
                                               max_value=cast(high), value=cast(mid))


with st.form("input"):
    values = {}
    st.subheader("Profil pelanggan")
    isian(PROFIL, values)
    st.subheader("Riwayat belanja")
    isian(RIWAYAT, values)
    submitted = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([values], columns=meta["columns"])
    label = "Berlangganan" if model.predict(row)[0] == 1 else "Tidak berlangganan"
    score = model.predict_proba(row)[0, 1]
    with st.container(border=True):
        st.subheader(label if meta["usable"] else f"Keluaran demo: {label}")
        st.write(f"Skor kelas berlangganan: {score:.2f}. Skor ini belum dikalibrasi, jadi bukan peluang pasti.")

st.divider()
st.caption(f"Model {meta['model_name']}. ROC-AUC data uji {meta['test_auc']:.3f} "
           f"(CI 95%: {meta['ci_low']:.3f}–{meta['ci_high']:.3f}). Proyek akademik Data Mining.")