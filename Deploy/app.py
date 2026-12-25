import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pindah Kerja", layout="wide")

@st.cache_resource
def load():
        return joblib.load(Path(__file__).parent / "model.joblib")

art = load()
st.title("Prediksi Keinginan Pindah Kerja")
st.caption(f"Model: {art['name']}")

with st.form("input"):
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(art["features"]):
        label = f.replace("_", " ").title()
        with cols[i % 3]:
            if f in art["options"]:
                v = st.selectbox(label, ["(tidak diisi)"] + art["options"][f])
                values[f] = np.nan if v == "(tidak diisi)" else v
            else:
                step = 0.001 if f == "indeks_pembangunan_kota" else 1.0
                values[f] = st.number_input(label, value=float(art["medians"][f]),
                                            step=step, format="%.3f" if step < 1 else "%.1f")
    submit = st.form_submit_button("Prediksi")

if submit:
    row = pd.DataFrame([{c: values.get(c, np.nan) for c in art["all_columns"]}])
    prob = art["model"].predict_proba(row)[0, 1]
    if art["model"].predict(row)[0] == 1:
        st.warning("Peserta diprediksi INGIN pindah kerja")
    else:
        st.success("Peserta diprediksi TIDAK ingin pindah kerja")
    st.metric("Skor model untuk kelas pindah kerja", f"{prob:.1%}")
    st.progress(float(prob))

with st.expander("Performa model dan faktor berpengaruh"):
    st.write({k: round(float(v), 4) for k, v in art["metrics"].items()})
    st.bar_chart(pd.Series(art["importance"]))
    st.write("Skor berasal dari model dengan pembobotan kelas, bukan probabilitas pasti.")
