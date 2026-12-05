"""Bước 3: trích xuất đặc trưng.

  - TF-IDF với n-gram 1–3 (đề yêu cầu), thử nhiều giới hạn số đặc trưng.
  - Word2Vec và FastText huấn luyện CHỈ trên train của cách chia ngẫu nhiên.
    Vector của một đánh giá là trung bình vector các từ.
  - So sánh: số chiều, thời gian, bộ nhớ, và Macro-F1 trên val với cùng một mô hình
    tuyến tính đơn giản (để so cách biểu diễn, chưa phải chọn mô hình).

Chạy (sau src.preprocess):  python -m src.features
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .config import (FILE_SACH, MAU_NHAN, NHAN, SEED, TEN_NHAN, THU_MUC_KET_QUA,
                     THU_MUC_MO_HINH, dau_vao)

RA = THU_MUC_KET_QUA / "dac_trung"
FILE_W2V = THU_MUC_MO_HINH / "word2vec.model"
FILE_FT = THU_MUC_MO_HINH / "fasttext.model"
SO_CHIEU = 100
TU_KIEM_TRA = ["delicious", "awful", "bland", "okay", "not", "coffee", "expensive"]


def tao_tfidf(ngram=(1, 3), so_dac_trung=200_000, min_df=5):
    """Văn bản đã làm sạch nên chỉ cần tách theo khoảng trắng."""
    return TfidfVectorizer(ngram_range=ngram, max_features=so_dac_trung, min_df=min_df,
                           sublinear_tf=True, lowercase=False, token_pattern=r"\S+", dtype=np.float32)


def tach_tu(van_ban):
    return [s.split() for s in van_ban]


def huan_luyen_nhung(cau, loai="word2vec", seed=SEED, workers=8):
    """Học vector từ. Chạy nhiều luồng nên mỗi lần học lại có thể lệch rất ít; vì vậy
    mô hình được lưu lại và các bước sau nạp file thay vì học lại."""
    chung = dict(vector_size=SO_CHIEU, window=5, min_count=5, sg=1, epochs=5, seed=seed,
                 workers=workers)
    if loai == "word2vec":
        return Word2Vec(sentences=cau, **chung)
    return FastText(sentences=cau, bucket=200_000, min_n=3, max_n=5, **chung)


class VectorTrungBinh(TransformerMixin, BaseEstimator):
    """Vector của văn bản = trung bình vector các từ có trong từ điển.
    Văn bản không có từ nào trong từ điển nhận vector 0 (FastText vẫn ghép được từ lạ)."""

    def __init__(self, vector_tu=None):
        self.vector_tu = vector_tu

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        kv = self.vector_tu
        ra = np.zeros((len(X), kv.vector_size), dtype=np.float32)
        co_tu_la = hasattr(kv, "buckets_word") or type(kv).__name__ == "FastTextKeyedVectors"
        for i, s in enumerate(X):
            tu = s.split() if co_tu_la else [w for w in s.split() if w in kv.key_to_index]
            if tu:
                ra[i] = kv[tu].mean(axis=0)
        return ra


def danh_gia_nhanh(Xtr, ytr, Xva, yva, mat_do):
    """Cùng một mô hình tuyến tính cho mọi cách biểu diễn."""
    if not mat_do:                                    # vector dày: chuẩn hóa để hồi quy hội tụ
        chuan = StandardScaler().fit(Xtr)
        Xtr, Xva = chuan.transform(Xtr), chuan.transform(Xva)
    mh = LogisticRegression(class_weight="balanced", max_iter=1000, C=2.0, random_state=SEED)
    mh.fit(Xtr, ytr)
    f1 = f1_score(yva, mh.predict(Xva), labels=list(NHAN), average=None)
    return {"macro_f1": float(np.mean(f1)), **{f"f1_{n}": float(v) for n, v in zip(NHAN, f1)}}


def du_lieu():
    b = pd.read_parquet(FILE_SACH)
    b["dau_vao"] = dau_vao(b)
    return (b[b["chia_ngau_nhien"] == "train"].reset_index(drop=True),
            b[b["chia_ngau_nhien"] == "val"].reset_index(drop=True))


def so_sanh_tfidf(train, val, cau_hinh):
    dong = []
    for ngram, so in cau_hinh:
        t = time.perf_counter()
        vec = tao_tfidf(ngram, so)
        Xtr = vec.fit_transform(train["dau_vao"])
        t_hoc = time.perf_counter() - t
        Xva = vec.transform(val["dau_vao"])
        mb = (Xtr.data.nbytes + Xtr.indices.nbytes + Xtr.indptr.nbytes) / 1e6
        dong.append({"cach": f"TF-IDF {ngram[0]}-{ngram[1]} gram", "so_chieu": Xtr.shape[1],
                     "khong_rong_tb": Xtr.nnz / Xtr.shape[0], "giay_trich": t_hoc, "mb_train": mb,
                     **danh_gia_nhanh(Xtr, train["nhan"], Xva, val["nhan"], True)})
        print(dong[-1], flush=True)
    return dong


def so_sanh_nhung(train, val):
    THU_MUC_MO_HINH.mkdir(parents=True, exist_ok=True)
    cau = tach_tu(train["dau_vao"])
    dong, mo_hinh = [], {}
    for loai, file in (("word2vec", FILE_W2V), ("fasttext", FILE_FT)):
        t = time.perf_counter()
        mh = huan_luyen_nhung(cau, loai)
        t_hoc = time.perf_counter() - t
        mh.save(str(file))
        mo_hinh[loai] = mh
        bien = VectorTrungBinh(mh.wv)
        t = time.perf_counter()
        Xtr, Xva = bien.transform(train["dau_vao"]), bien.transform(val["dau_vao"])
        dong.append({"cach": f"{'Word2Vec' if loai == 'word2vec' else 'FastText'} trung bình",
                     "so_chieu": SO_CHIEU, "khong_rong_tb": SO_CHIEU, "giay_trich": t_hoc + time.perf_counter() - t,
                     "mb_train": Xtr.nbytes / 1e6, "so_tu_vung": len(mh.wv.key_to_index),
                     **danh_gia_nhanh(Xtr, train["nhan"], Xva, val["nhan"], False)})
        print(dong[-1], flush=True)
    return dong, mo_hinh


def tu_gan_nghia(mo_hinh):
    dong = []
    for loai, mh in mo_hinh.items():
        for w in TU_KIEM_TRA:
            dong.append({"mo_hinh": loai, "tu": w,
                         "gan_nghia": ", ".join(t for t, _ in mh.wv.most_similar(w, topn=6))})
    return pd.DataFrame(dong)


def hinh_svd(train, so_mau=5_000):
    """Chiếu TF-IDF xuống 2 chiều bằng TruncatedSVD (PCA cho ma trận thưa) để nhìn phân bố nhãn."""
    vec = tao_tfidf((1, 2), 50_000)
    X = vec.fit_transform(train["dau_vao"])
    svd = TruncatedSVD(n_components=2, random_state=SEED).fit(X)
    mau = train.groupby("nhan", group_keys=False).sample(n=so_mau, random_state=SEED)
    Z = svd.transform(vec.transform(mau["dau_vao"]))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for n in ("tich_cuc", "tieu_cuc", "trung_lap"):
        o = (mau["nhan"] == n).to_numpy()
        ax.scatter(Z[o, 0], Z[o, 1], s=5, alpha=0.35, color=MAU_NHAN[n], label=TEN_NHAN[n],
                   edgecolors="none")
    ty_le = svd.explained_variance_ratio_ * 100
    ax.set(xlabel=f"Thành phần 1 ({ty_le[0]:.1f}% phương sai)".replace(".", ","),
           ylabel=f"Thành phần 2 ({ty_le[1]:.1f}% phương sai)".replace(".", ","),
           title=f"TF-IDF chiếu xuống 2 chiều ({so_mau:,} đánh giá mỗi nhãn)".replace(",", "."))
    ax.legend(markerscale=4, frameon=False)
    for truc in (ax.xaxis, ax.yaxis):
        truc.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.grid(color="#e1e0d9", linewidth=0.6)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    fig.savefig(RA / "h7_svd_2_chieu.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ty_le


CAU_HINH_TFIDF = [((1, 1), 50_000), ((1, 2), 50_000), ((1, 2), 200_000),
                  ((1, 3), 50_000), ((1, 3), 200_000), ((1, 3), 500_000)]


def chay():
    RA.mkdir(parents=True, exist_ok=True)
    train, val = du_lieu()
    dong = so_sanh_tfidf(train, val, CAU_HINH_TFIDF)
    dong_nhung, mo_hinh = so_sanh_nhung(train, val)
    bang = pd.DataFrame(dong + dong_nhung)
    bang.to_csv(RA / "so_sanh_dac_trung.csv", index=False, encoding="utf-8")
    gan = tu_gan_nghia(mo_hinh)
    gan.to_csv(RA / "tu_gan_nghia.csv", index=False, encoding="utf-8")
    ty_le = hinh_svd(train)
    return bang, gan, ty_le


if __name__ == "__main__":
    bang, gan, ty_le = chay()
    with pd.option_context("display.width", 220, "display.max_colwidth", 80):
        print(bang.round(4).to_string(index=False))
        print(gan.to_string(index=False))
    print("SVD 2 thành phần giải thích (%):", ty_le.round(2))
