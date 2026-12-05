"""Bước 2b: thí nghiệm đối chứng cho các lựa chọn tiền xử lý.

Mỗi phương án chỉ đổi một yếu tố, cùng một mô hình đơn giản (TF-IDF 1–2 gram +
hồi quy logistic có trọng số lớp), học trên train và chấm trên VAL của cách chia
ngẫu nhiên. Tập test không được dùng ở đây.

Chạy (sau src.preprocess):  python -m src.doi_chung_tien_xu_ly
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .config import FILE_SACH, NHAN, SEED, THU_MUC_KET_QUA, TU_DUNG

RA = THU_MUC_KET_QUA / "tien_xu_ly"

PHUONG_AN = {
    "A. Văn bản đã làm sạch, giữ từ dừng": ("van_ban", None),
    "B. Bỏ từ dừng, giữ từ phủ định": ("van_ban", TU_DUNG),
    "C. Bỏ toàn bộ từ dừng, kể cả not, no, never": ("van_ban", sorted(ENGLISH_STOP_WORDS)),
    "D. Thêm tiêu đề vào văn bản": ("tieu_de_van_ban", None),
    "E. Văn bản gốc, không làm sạch": ("text", None),
}


def mot_phuong_an(ten, cot, tu_dung, train, val):
    t = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True,
                          stop_words=tu_dung, lowercase=True)
    Xtr, Xva = vec.fit_transform(train[cot]), vec.transform(val[cot])
    mh = LogisticRegression(class_weight="balanced", max_iter=1000, C=2.0, random_state=SEED)
    mh.fit(Xtr, train["nhan"])
    du = mh.predict(Xva)
    f1 = f1_score(val["nhan"], du, labels=list(NHAN), average=None)
    return {"phuong_an": ten, "macro_f1": float(np.mean(f1)),
            **{f"f1_{n}": float(v) for n, v in zip(NHAN, f1)},
            "so_dac_trung": Xtr.shape[1], "giay": time.perf_counter() - t}


def chay():
    b = pd.read_parquet(FILE_SACH)
    b["tieu_de_van_ban"] = b["tieu_de"] + " . " + b["van_ban"]
    train = b[b["chia_ngau_nhien"] == "train"]
    val = b[b["chia_ngau_nhien"] == "val"]
    ket_qua = Parallel(n_jobs=len(PHUONG_AN))(
        delayed(mot_phuong_an)(ten, cot, td, train, val) for ten, (cot, td) in PHUONG_AN.items())
    bang = pd.DataFrame(ket_qua)
    RA.mkdir(parents=True, exist_ok=True)
    bang.to_csv(RA / "doi_chung.csv", index=False, encoding="utf-8")
    return bang


if __name__ == "__main__":
    print(chay().round(4).to_string(index=False))
