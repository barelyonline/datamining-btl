"""Bước 5: đánh giá trên tập test (lần đầu tiên dùng tới test).

Tham số của mọi mô hình đã chốt ở Bước 4 (CV / val); ở đây không chỉnh gì thêm.

Phần chạy:
  test   mọi mô hình trên test của cách chia ngẫu nhiên; thêm một dòng "chỉ nội dung"
  seed   chia lại ngẫu nhiên với 5 seed khác, học lại MNB / Linear SVM / hồi quy logistic
  chia   cách chia theo thời gian (test = năm 2012) và theo người dùng, ba mô hình như trên
  gpu    Bi-LSTM cho cách chia thời gian, người dùng và 3 seed (Word2Vec học lại trên từng train)
  hinh   ma trận nhầm lẫn, biểu đồ, phân tích lỗi (đọc kết quả các phần trên)

Chạy:  python -m src.danh_gia test seed chia      (CPU)
       python -m src.danh_gia gpu                 (GPU, chạy song song được)
       python -m src.danh_gia hinh
"""
import ast
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import FILE_SACH, NHAN, SEED, TEN_NHAN, THU_MUC_KET_QUA, THU_MUC_MO_HINH, dau_vao
from .features import FILE_FT, FILE_W2V, VectorTrungBinh, huan_luyen_nhung, tach_tu, tao_tfidf
from .preprocess import chia_ngau_nhien

RA = THU_MUC_KET_QUA / "danh_gia"
TOM_TAT = THU_MUC_KET_QUA / "mo_hinh"
SEED_PHU = [1, 2, 3, 4, 5]
SEED_BILSTM = [1, 2, 3]
THU = "DG_THU" in os.environ                       # chạy thử nhanh trên mẫu nhỏ


def ghi(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def diem(y, p):
    f1 = f1_score(y, p, labels=list(NHAN), average=None)
    return {"macro_f1": float(f1.mean()), "accuracy": accuracy_score(y, p),
            **{f"f1_{n}": float(v) for n, v in zip(NHAN, f1)}}


def doc_du_lieu():
    b = pd.read_parquet(FILE_SACH)
    b["dau_vao"] = dau_vao(b)
    if THU:
        b = b.groupby("nhan", group_keys=False).sample(frac=0.03, random_state=1)
    return b


def tham_so(file, ten):
    t = pd.read_csv(TOM_TAT / file)
    return ast.literal_eval(t.loc[t["mo_hinh"] == ten, "tham_so_tot"].iloc[0].split(" (")[0])


def mo_hinh_tfidf():
    """Ba mô hình TF-IDF với tham số tốt nhất của Bước 4 (chưa học)."""
    svm, lr, mnb = (tham_so("tom_tat_tfidf.csv", t) for t in
                    ("Linear SVM (TF-IDF)", "Hồi quy logistic (TF-IDF)", "MNB (TF-IDF)"))
    return {
        "MNB (TF-IDF)": MultinomialNB(**mnb),
        "Linear SVM (TF-IDF)": LinearSVC(class_weight="balanced", random_state=SEED, **svm),
        "Hồi quy logistic (TF-IDF)": LogisticRegression(class_weight="balanced", max_iter=300,
                                                         random_state=SEED, **lr),
    }


def hoc_ba_mo_hinh(tr, te, nhan_cach_chia):
    """Học TF-IDF một lần trên train rồi học ba mô hình; trả về các dòng kết quả."""
    dong = []
    t = time.perf_counter()
    vec = tao_tfidf()
    Xtr = vec.fit_transform(tr["dau_vao"])
    Xte = vec.transform(te["dau_vao"])
    giay_vec = time.perf_counter() - t
    for ten, mh in mo_hinh_tfidf().items():
        t = time.perf_counter()
        mh.fit(Xtr, tr["nhan"])
        giay = time.perf_counter() - t
        dong.append({"cach_chia": nhan_cach_chia, "mo_hinh": ten, "so_train": len(tr), "so_test": len(te),
                     **diem(te["nhan"], mh.predict(Xte)), "giay_hoc": giay + giay_vec})
        ghi(f"  {nhan_cach_chia} | {ten}: macro-F1 {dong[-1]['macro_f1']:.4f}")
    return dong


# ---------------------------------------------------------------- phần test
def nap_bilstm(file=THU_MUC_MO_HINH / "bilstm.pt"):
    import torch
    from .bilstm import BiLSTM
    goi = torch.load(file, map_location="cpu", weights_only=False)
    w = goi["state"]["nhung.weight"]
    mh = BiLSTM(np.zeros(tuple(w.shape), dtype=np.float32), goi["cau_hinh"]["an"], goi["cau_hinh"]["dropout"])
    mh.load_state_dict(goi["state"])
    return mh, goi


def du_doan_bilstm(mh, goi, van_ban):
    import torch
    from .bilstm import du_doan, ma_hoa
    may = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mh = mh.to(may)
    X, do = ma_hoa(van_ban, goi["tu_dien"], goi["cau_hinh"]["do_dai"])
    return np.array(goi["nhan"])[du_doan(mh, X, do, may)]


def chay_test(b):
    from gensim.models import FastText, Word2Vec
    tr = b[b["chia_ngau_nhien"] == "train"]
    te = b[b["chia_ngau_nhien"] == "test"]
    y = te["nhan"].to_numpy()
    ghi("test ngẫu nhiên:", len(te), "dòng; train:", len(tr))
    du_doan = pd.DataFrame({"review_id": te["review_id"].to_numpy(), "nhan": y})
    dong = []

    def them(ten, nhom, p, giay_du_doan, giay_hoc=np.nan):
        du_doan[ten] = p
        dong.append({"mo_hinh": ten, "nhom": nhom, **diem(y, p), "giay_hoc": giay_hoc,
                     "ms_moi_1000_danh_gia": giay_du_doan / len(te) * 1e6})
        ghi(f"  {ten}: macro-F1 {dong[-1]['macro_f1']:.4f}")

    them("Luôn đoán lớp đông nhất", "cơ sở", np.full(len(te), tr["nhan"].mode()[0]), 0.0, 0.0)
    gio_hoc = pd.concat([pd.read_csv(TOM_TAT / f) for f in ("tom_tat_tfidf.csv", "tom_tat_rf.csv",
                                                             "tom_tat_nhung.csv")]).set_index("mo_hinh")["giay_hoc_lai"]
    for ten, file in (("MNB (TF-IDF)", "mnb_tfidf"), ("Linear SVM (TF-IDF)", "svm_tfidf"),
                      ("Hồi quy logistic (TF-IDF)", "lr_tfidf"), ("Random Forest (TF-IDF)", "rf_tfidf")):
        if THU and file == "rf_tfidf":
            continue
        mh = joblib.load(THU_MUC_MO_HINH / f"{file}.joblib")
        t = time.perf_counter()
        p = mh.predict(te["dau_vao"])
        them(ten, "tfidf", p, time.perf_counter() - t, gio_hoc.get(ten, np.nan))

    # mô hình trên vector trung bình: Linear SVM và hồi quy logistic học lại (vài chục giây),
    # Random Forest nạp từ file đã lưu ở Bước 4
    for ten_nhung, file, lop in (("Word2Vec", FILE_W2V, Word2Vec), ("FastText", FILE_FT, FastText)):
        bien = VectorTrungBinh(lop.load(str(file)).wv)
        Xtr, Xte = bien.transform(tr["dau_vao"]), bien.transform(te["dau_vao"])
        for ten_mh, cuoi in (("Linear SVM", LinearSVC(class_weight="balanced", dual=False, random_state=SEED)),
                             ("Hồi quy logistic", LogisticRegression(class_weight="balanced", max_iter=500,
                                                                     random_state=SEED))):
            ten = f"{ten_mh} ({ten_nhung})"
            cuoi.set_params(**tham_so("tom_tat_nhung.csv", ten))
            mh = Pipeline([("chuan", StandardScaler()), ("mh", cuoi)])
            t = time.perf_counter()
            mh.fit(Xtr, tr["nhan"])
            giay = time.perf_counter() - t
            t = time.perf_counter()
            them(ten, "nhúng", mh.predict(Xte), time.perf_counter() - t, giay)
        if not THU:
            mh = joblib.load(THU_MUC_MO_HINH / f"{ten_nhung.lower()}_rf.joblib")
            t = time.perf_counter()
            them(f"Random Forest ({ten_nhung})", "nhúng", mh.predict(Xte), time.perf_counter() - t,
                 gio_hoc.get(f"Random Forest ({ten_nhung})", np.nan))

    if not THU:
        mh, goi = nap_bilstm()
        t = time.perf_counter()
        p = du_doan_bilstm(mh, goi, te["dau_vao"])
        giay_bl = pd.read_csv(TOM_TAT / "bilstm_luoi.csv").sort_values("macro_f1_val")["giay"].iloc[-1]
        them("Bi-LSTM", "học sâu", p, time.perf_counter() - t, giay_bl)

    # dòng so sánh: Linear SVM chỉ dùng nội dung (bỏ tiêu đề)
    svm = joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib")
    from sklearn.base import clone
    chi_nd = clone(svm)
    t = time.perf_counter()
    chi_nd.fit(tr["van_ban"], tr["nhan"])
    giay = time.perf_counter() - t
    t = time.perf_counter()
    them("Linear SVM (TF-IDF), chỉ nội dung", "so sánh đầu vào", chi_nd.predict(te["van_ban"]),
         time.perf_counter() - t, giay)

    RA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dong).to_csv(RA / "ket_qua_test.csv", index=False, encoding="utf-8")
    du_doan.to_parquet(RA / "du_doan_test.parquet", index=False)


# ---------------------------------------------------------------- phần seed và cách chia
def chay_seed(b):
    dong = []
    for s in SEED_PHU:
        nhom = chia_ngau_nhien(b, seed=s)
        ghi("seed", s)
        dong += [{**d, "seed": s} for d in hoc_ba_mo_hinh(b[nhom == "train"], b[nhom == "test"], f"ngẫu nhiên, seed {s}")]
        pd.DataFrame(dong).to_csv(RA / "ket_qua_seed.csv", index=False, encoding="utf-8")


def chay_chia(b):
    dong = []
    for cot, ten in (("chia_thoi_gian", "theo thời gian (test 2012)"), ("chia_nguoi_dung", "theo người dùng")):
        dong += hoc_ba_mo_hinh(b[b[cot] == "train"], b[b[cot] == "test"], ten)
        pd.DataFrame(dong).to_csv(RA / "ket_qua_cach_chia.csv", index=False, encoding="utf-8")


def chay_gpu(b):
    """Bi-LSTM, cấu hình tốt nhất Bước 4. Word2Vec học lại trên train của từng cách chia
    để không dùng từ vựng của tập khác. Dừng sớm theo val của chính cách chia đó."""
    import torch
    from .bilstm import du_doan, huan_luyen, ma_hoa
    cfg = nap_bilstm()[1]["cau_hinh"] if not THU else {"an": 32, "dropout": 0.3, "do_dai": 50}
    may = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chi = {n: i for i, n in enumerate(NHAN)}
    cach = [("chia_thoi_gian", "theo thời gian (test 2012)", None),
            ("chia_nguoi_dung", "theo người dùng", None)]
    cach += [(None, f"ngẫu nhiên, seed {s}", s) for s in SEED_BILSTM]
    dong = []
    for cot, ten, s in cach:
        nhom = b[cot] if cot else chia_ngau_nhien(b, seed=s)
        tr, va, te = (b[nhom == k] for k in ("train", "val", "test"))
        ghi("Bi-LSTM", ten, "| học Word2Vec trên", len(tr))
        t = time.perf_counter()
        kv = huan_luyen_nhung(tach_tu(tr["dau_vao"]), "word2vec").wv
        tu_dien = {w: i + 2 for i, w in enumerate(kv.index_to_key)}
        nhung = np.zeros((len(tu_dien) + 2, kv.vector_size), dtype=np.float32)
        nhung[2:], nhung[1] = kv.vectors, kv.vectors.mean(axis=0)
        (Xtr, dtr), (Xva, dva), (Xte, dte) = (ma_hoa(x["dau_vao"], tu_dien, cfg["do_dai"]) for x in (tr, va, te))
        mh, f1_val, ls = huan_luyen(cfg, nhung, Xtr, dtr, tr["nhan"].map(chi).to_numpy(),
                                    Xva, dva, va["nhan"].map(chi).to_numpy(), may)
        p = np.array(NHAN)[du_doan(mh, Xte, dte, may)]
        dong.append({"cach_chia": ten, "mo_hinh": "Bi-LSTM", "so_train": len(tr), "so_test": len(te),
                     **diem(te["nhan"], p), "macro_f1_val": f1_val, "so_epoch": len(ls),
                     "giay_hoc": time.perf_counter() - t, **({"seed": s} if s else {})})
        ghi(f"  {ten} | Bi-LSTM: macro-F1 {dong[-1]['macro_f1']:.4f}")
        pd.DataFrame(dong).to_csv(RA / "ket_qua_bilstm_cach_chia.csv", index=False, encoding="utf-8")


# ---------------------------------------------------------------- phần hình và phân tích lỗi
def ve_ma_tran(du_doan, cac_mo_hinh, file):
    fig, truc = plt.subplots(1, len(cac_mo_hinh), figsize=(4.3 * len(cac_mo_hinh), 4))
    ten = [TEN_NHAN[n] for n in NHAN]
    for ax, mh in zip(np.atleast_1d(truc), cac_mo_hinh):
        m = confusion_matrix(du_doan["nhan"], du_doan[mh], labels=list(NHAN))
        ty_le = m / m.sum(axis=1, keepdims=True)
        ax.imshow(ty_le, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                nhan_o = f"{ty_le[i, j] * 100:.1f}%".replace(".", ",") + f"\n({m[i, j]:,})".replace(",", ".")
                ax.text(j, i, nhan_o,
                        ha="center", va="center", fontsize=9, color="white" if ty_le[i, j] > 0.6 else "#222")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=ten, yticklabels=ten,
               xlabel="Dự đoán", ylabel="Thực tế" if ax is np.atleast_1d(truc)[0] else "", title=mh)
    fig.tight_layout()
    fig.savefig(RA / file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def ve_cot(kq):
    k = kq[kq["nhom"] != "so sánh đầu vào"].sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(k) + 1))
    mau = {"cơ sở": "#b4b2a9", "tfidf": "#2a78d6", "nhúng": "#7f77dd", "học sâu": "#1baf7a"}
    ax.barh(k["mo_hinh"], k["macro_f1"], color=[mau[n] for n in k["nhom"]])
    for i, v in enumerate(k["macro_f1"]):
        ax.text(v + 0.005, i, f"{v:.3f}".replace(".", ","), va="center", fontsize=9)
    ax.set(xlim=(0, 0.85), xlabel="Macro-F1 trên tập test")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(RA / "h9_macro_f1_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def phan_tich_loi(b, du_doan, mh="Linear SVM (TF-IDF)"):
    d = du_doan.merge(b[["review_id", "score", "so_tu", "summary", "text"]], on="review_id")
    d["dung"] = d["nhan"] == d[mh]
    # 1) Macro-F1 theo độ dài văn bản
    d["nhom_do_dai"] = pd.qcut(d["so_tu"], 4, labels=["ngắn nhất 25%", "25–50%", "50–75%", "dài nhất 25%"])
    theo_dai = pd.DataFrame([{"nhom_do_dai": g, "so_tu_tu": x["so_tu"].min(), "so_tu_den": x["so_tu"].max(),
                              **{f"macro_f1 {m}": diem(x["nhan"], x[m])["macro_f1"] for m in (mh, "Bi-LSTM") if m in x}}
                             for g, x in d.groupby("nhom_do_dai", observed=True)])
    theo_dai.to_csv(RA / "loi_theo_do_dai.csv", index=False, encoding="utf-8")
    # 2) Dự đoán theo từng số sao
    theo_sao = pd.crosstab(d["score"], d[mh], normalize="index").reindex(columns=list(NHAN))
    theo_sao.to_csv(RA / "du_doan_theo_so_sao.csv", encoding="utf-8")
    # 3) Ví dụ lỗi để đọc
    vi_du = []
    for that, doan, ten in (("trung_lap", None, "trung lập bị đoán sai"),
                            ("tieu_cuc", "tich_cuc", "tiêu cực bị đoán tích cực"),
                            ("tich_cuc", "tieu_cuc", "tích cực bị đoán tiêu cực")):
        o = (d["nhan"] == that) & ~d["dung"] & ((d[mh] == doan) if doan else True)
        x = d[o].sample(min(25, int(o.sum())), random_state=SEED)
        vi_du.append(x.assign(loai_loi=ten)[["loai_loi", "score", "nhan", mh, "summary", "text"]])
    vi_du = pd.concat(vi_du)
    vi_du["text"] = vi_du["text"].str.slice(0, 400)
    vi_du.to_csv(RA / "vi_du_loi.csv", index=False, encoding="utf-8")
    return theo_dai, theo_sao


def chay_hinh(b):
    kq = pd.read_csv(RA / "ket_qua_test.csv")
    du_doan = pd.read_parquet(RA / "du_doan_test.parquet")
    for nhom, file in ((("Linear SVM (TF-IDF)", "Bi-LSTM"), "h8_ma_tran_nham_lan.png"),
                       (("MNB (TF-IDF)", "Random Forest (TF-IDF)"), "h8b_ma_tran_nham_lan_phu.png")):
        co = [m for m in nhom if m in du_doan]
        if co:
            ve_ma_tran(du_doan, co, file)
    ve_cot(kq)
    theo_dai, theo_sao = phan_tich_loi(b, du_doan)
    print(theo_dai.round(4).to_string(index=False))
    print(theo_sao.round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if THU:
        RA = RA.with_name("danh_gia_thu")
    RA.mkdir(parents=True, exist_ok=True)
    b = doc_du_lieu()
    cac = {"test": chay_test, "seed": chay_seed, "chia": chay_chia, "gpu": chay_gpu, "hinh": chay_hinh}
    for p in sys.argv[1:] or ["test", "seed", "chia", "hinh"]:
        ghi("=== phần", p)
        cac[p](b)
    ghi("xong")
