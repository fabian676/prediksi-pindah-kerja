import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLACEHOLDERS = {"", "?", "-", "--", "nan", "null", "n/a", "na", "unknown",
                "tidak diketahui","tidak diisi", "missing", "error"}
NUMERIC = ["indeks_pembangunan_kota", "lama_pengalaman_thn", "jeda_pindah_kerja_thn",
           "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai", "skor_kepuasan_kerja",
           "persentase_kenaikan_gaji", "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta"]
# Batas logis (asumsi, sesuaikan dengan hasil EDA)
RANGES = {"indeks_pembangunan_kota": (0, 1), "lama_pengalaman_thn": (0, 50),
          "jeda_pindah_kerja_thn": (0, 50), "jam_pelatihan": (0, 1000),
          "skor_tes_awal": (0, 100), "jumlah_modul_selesai": (0, 500),
          "skor_kepuasan_kerja": (0, 100), "persentase_kenaikan_gaji": (-100, 200),
          "jarak_rumah_ke_kantor_km": (0, 500), "estimasi_gaji_bulanan_juta": (0, 500)}
SYNONYMS = {
    "jenis_kelamin": {"l": "laki-laki", "pria": "laki-laki", "male": "laki-laki",
                      "laki laki": "laki-laki", "p": "perempuan", "wanita": "perempuan",
                      "female": "perempuan"},
    "ukuran_perusahaan": {"10/49": "10-49", "oct-49": "10-49"},
}

def to_number(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip().lower()
    if s in ("never", "tidak pernah", "belum pernah"):
        return 0.0
    m = re.search(r"-?\d+(?:[.,]\d+)?", s)
    if not m:
        return np.nan
    v = float(m.group().replace(",", "."))
    return v + 1 if s.startswith(">") else v - 1 if s.startswith("<") else v

def to_category(x):
    if pd.isna(x):
        return np.nan
    s = re.sub(r"[\s_]+", " ", str(x).strip().lower())
    return np.nan if s in PLACEHOLDERS else s

def clean(df):
    out = df.copy()
    for c in out.columns:
        if c in NUMERIC:
            v = out[c].map(to_number).astype(float)
            lo, hi = RANGES[c]
            out[c] = v.where(v.between(lo, hi))
        elif c not in ("id_peserta", "tanggal_daftar", "ingin_pindah_kerja"):
            s = out[c].map(to_category).astype(object)
            out[c] = s.replace(SYNONYMS.get(c, {}))
    return out

class IQRClipper(BaseEstimator, TransformerMixin):
    """Batas outlier dipelajari hanya dari data latih."""
    def fit(self, X, y=None):
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.low_ = np.where(iqr > 0, q1 - 1.5 * iqr, -np.inf)
        self.high_ = np.where(iqr > 0, q3 + 1.5 * iqr, np.inf)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
