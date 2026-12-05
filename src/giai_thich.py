"""Bước 6: giải thích mô hình.

  1. Thử hiệu chỉnh xác suất cho Linear SVM (hồi quy sigmoid trên val). Kết quả: xác suất
     khớp thực tế hơn nhưng nhãn nghiêng về lớp đông, Macro-F1 giảm; nên LIME và app dùng
     softmax điểm quyết định để giữ đúng nhãn SVM chọn.
  2. Linear SVM: các n-gram có hệ số lớn nhất mỗi lớp (giải thích toàn cục).
  3. Random Forest: độ quan trọng đặc trưng (giảm tạp chất, không chỉ ra hướng lớp nào).
  4. LIME cho từng đánh giá, so sánh Linear SVM với Bi-LSTM trên cùng câu;
     kiểm tra độ ổn định của LIME khi đổi seed.

Chạy:  python -m src.giai_thich
"""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score

from .config import FILE_SACH, MAU_NHAN, NHAN, SEED, TEN_NHAN, THU_MUC_KET_QUA, THU_MUC_MO_HINH, dau_vao
from .preprocess import lam_sach

RA = THU_MUC_KET_QUA / "giai_thich"
FILE_SVM_XS = THU_MUC_MO_HINH / "svm_tfidf_xac_suat.joblib"
SO_MAU_LIME = 2000


def ghi(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lam_sach_dau_vao(tieu_de, noi_dung):
    """Đầu vào cho mô hình từ tiêu đề và nội dung thô (dùng cho app)."""
    b = pd.DataFrame({"tieu_de": lam_sach(pd.Series([tieu_de or ""])),
                      "van_ban": lam_sach(pd.Series([noi_dung or ""]))})
    return dau_vao(b).iloc[0]


# ---------------------------------------------------------------- 1. hiệu chỉnh xác suất
def hieu_chinh(b):
    svm = joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib")
    va = b[b["chia_ngau_nhien"] == "val"]
    te = b[b["chia_ngau_nhien"] == "test"]
    xs = CalibratedClassifierCV(FrozenEstimator(svm), method="sigmoid").fit(va["dau_vao"], va["nhan"])
    joblib.dump(xs, FILE_SVM_XS, compress=3)
    p = xs.predict_proba(te["dau_vao"])
    du_doan = xs.classes_[p.argmax(1)]
    goc = svm.predict(te["dau_vao"])
    tin = p.max(1)
    dung = du_doan == te["nhan"].to_numpy()
    # bảng độ tin cậy: trong mỗi khoảng xác suất, tỷ lệ đoán đúng thực tế là bao nhiêu
    khoang = pd.cut(tin, [0, .5, .6, .7, .8, .9, 1.0])
    bang = pd.DataFrame({"khoang": khoang, "dung": dung, "tin": tin}).groupby("khoang", observed=True).agg(
        so_danh_gia=("dung", "size"), xac_suat_tb=("tin", "mean"), ty_le_dung=("dung", "mean")).reset_index()
    bang["khoang"] = bang["khoang"].astype(str)
    bang.to_csv(RA / "do_tin_cay.csv", index=False, encoding="utf-8")
    tom = {"macro_f1_svm_goc": f1_score(te["nhan"], goc, average="macro"),
           "macro_f1_sau_hieu_chinh": f1_score(te["nhan"], du_doan, average="macro"),
           "ty_le_doi_nhan": float((du_doan != goc).mean())}
    ghi("hiệu chỉnh:", {k: round(v, 4) for k, v in tom.items()})
    pd.DataFrame([tom]).to_csv(RA / "hieu_chinh.csv", index=False, encoding="utf-8")
    return xs, bang, tom


# ---------------------------------------------------------------- 2. hệ số Linear SVM
def he_so_svm(so=15):
    svm = joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib")
    ten = svm.named_steps["tfidf"].get_feature_names_out()
    mh = svm.named_steps["mh"]
    dong = []
    for k, lop in enumerate(mh.classes_):
        w = mh.coef_[k]
        for thu_tu, i in enumerate(np.argsort(w)[::-1][:so]):
            dong.append({"lop": lop, "hang": thu_tu + 1, "ngram": ten[i], "he_so": float(w[i])})
    bang = pd.DataFrame(dong)
    bang.to_csv(RA / "he_so_svm.csv", index=False, encoding="utf-8")
    fig, truc = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, lop in zip(truc, NHAN):
        x = bang[bang["lop"] == lop].iloc[::-1]
        ax.barh(x["ngram"], x["he_so"], color=MAU_NHAN[lop])
        ax.set_title(f"{TEN_NHAN[lop]}")
        ax.set_xlabel("Hệ số")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Linear SVM: {so} n-gram đẩy mạnh nhất về mỗi nhãn")
    fig.tight_layout()
    fig.savefig(RA / "h10_he_so_svm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bang


# ---------------------------------------------------------------- 3. Random Forest
def quan_trong_rf(so=20):
    rf = joblib.load(THU_MUC_MO_HINH / "rf_tfidf.joblib")
    ten = rf.named_steps["tfidf"].get_feature_names_out()
    imp = rf.named_steps["mh"].feature_importances_
    i = np.argsort(imp)[::-1][:so]
    bang = pd.DataFrame({"hang": range(1, so + 1), "ngram": ten[i], "do_quan_trong": imp[i]})
    bang.to_csv(RA / "quan_trong_rf.csv", index=False, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    x = bang.iloc[::-1]
    ax.barh(x["ngram"], x["do_quan_trong"], color="#2a78d6")
    ax.set(xlabel="Độ quan trọng (giảm tạp chất Gini, trung bình 300 cây)",
           title=f"Random Forest: {so} đặc trưng quan trọng nhất")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.4g}".replace(".", ","))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(RA / "h11_quan_trong_rf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bang


# ---------------------------------------------------------------- 4. LIME
def ham_xs_svm(svm):
    """Softmax của điểm quyết định SVM, theo thứ tự NHAN. Giữ đúng nhãn SVM chọn (argmax không đổi),
    nên LIME giải thích đúng quyết định của mô hình đã đánh giá. Đây là điểm tương đối, không phải
    xác suất đã hiệu chỉnh (hiệu chỉnh làm giảm Macro-F1, xem hieu_chinh.csv)."""
    thu_tu = [list(svm.classes_).index(n) for n in NHAN]

    def ham(van_ban):
        z = svm.decision_function(list(van_ban))[:, thu_tu]
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)
    return ham


def ham_xs_bilstm():
    import torch
    from .bilstm import ma_hoa
    from .danh_gia import nap_bilstm
    mh, goi = nap_bilstm()
    may = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mh = mh.to(may).eval()
    assert goi["nhan"] == list(NHAN)

    def ham(van_ban):
        X, do = ma_hoa(list(van_ban), goi["tu_dien"], goi["cau_hinh"]["do_dai"])
        ra = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                z = mh(torch.from_numpy(X[i:i + 1024]).to(may), torch.from_numpy(do[i:i + 1024]))
                ra.append(torch.softmax(z, 1).cpu().numpy())
        return np.vstack(ra)
    return ham


def giai_thich_lime(ham, van_ban, so_tu=8, seed=SEED, so_mau=SO_MAU_LIME):
    """Trọng số LIME của từng từ cho nhãn mô hình chọn. Trả về (nhãn, xác suất, [(từ, trọng số)])."""
    lime = LimeTextExplainer(class_names=list(NHAN), split_expression=r"\s+", bow=True, random_state=seed)
    p = ham([van_ban])[0]
    k = int(p.argmax())
    e = lime.explain_instance(van_ban, ham, num_features=so_tu, labels=[k], num_samples=so_mau)
    return NHAN[k], p, e.as_list(label=k)


def chon_vi_du(b):
    """Bốn đánh giá trong test, độ dài vừa phải để đọc được: đúng mỗi nhãn và một ca 5 sao bị đoán tiêu cực."""
    dd = pd.read_parquet(THU_MUC_KET_QUA / "danh_gia" / "du_doan_test.parquet")
    d = dd.merge(b[["review_id", "score", "so_tu", "summary", "text", "dau_vao"]], on="review_id")
    d = d[d["so_tu"].between(20, 45)]
    svm = "Linear SVM (TF-IDF)"
    dk = [("tich_cuc", "tich_cuc", 5), ("tieu_cuc", "tieu_cuc", 1), ("trung_lap", "trung_lap", 3),
          ("tich_cuc", "tieu_cuc", 5)]
    return pd.concat([d[(d["nhan"] == a) & (d[svm] == p) & (d["score"] == s)].sample(1, random_state=SEED)
                      for a, p, s in dk])


def ve_lime(vi_du, ket_qua):
    fig, truc = plt.subplots(len(vi_du), 2, figsize=(13, 3.1 * len(vi_du)))
    for r, (_, v) in enumerate(vi_du.iterrows()):
        for c, ten_mh in enumerate(("Linear SVM", "Bi-LSTM")):
            ax = truc[r, c]
            nhan, p, w = ket_qua[(v["review_id"], ten_mh)]
            w = w[::-1]
            ax.barh([t for t, _ in w], [x for _, x in w],
                    color=[MAU_NHAN[nhan] if x > 0 else "#b4b2a9" for _, x in w])
            ax.axvline(0, color="#888", linewidth=0.6)
            ax.set_title(f"{ten_mh}: {TEN_NHAN[nhan]} (điểm {p.max():.2f})".replace(".", ","), fontsize=10)
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:.3g}".replace(".", ","))
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        tieu_de = f"{v['score']} sao: \"{v['summary'][:60]}\""
        truc[r, 0].set_ylabel(tieu_de, fontsize=9, rotation=0, ha="right", va="center", labelpad=10)
    fig.suptitle("LIME: từ ủng hộ (màu) và phản đối (xám) nhãn được chọn", y=1.0)
    fig.tight_layout()
    fig.savefig(RA / "h12_lime.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def on_dinh_lime(ham, van_ban, top=5):
    """Chạy LIME hai lần với seed khác nhau; trả về tỷ lệ trùng của top từ (Jaccard)."""
    a = {t for t, _ in giai_thich_lime(ham, van_ban, so_tu=top, seed=1)[2]}
    c = {t for t, _ in giai_thich_lime(ham, van_ban, so_tu=top, seed=2)[2]}
    return len(a & c) / len(a | c)


def chay():
    sys.stdout.reconfigure(encoding="utf-8")
    RA.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(FILE_SACH)
    b["dau_vao"] = dau_vao(b)
    xs, bang_tin, _ = hieu_chinh(b)
    print(bang_tin.round(3).to_string(index=False))
    hs = he_so_svm()
    for lop in NHAN:
        ghi(lop, ", ".join(hs[hs["lop"] == lop]["ngram"].head(10)))
    rf = quan_trong_rf()
    ghi("RF:", ", ".join(rf["ngram"].head(15)))

    ham = {"Linear SVM": ham_xs_svm(joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib")), "Bi-LSTM": ham_xs_bilstm()}
    vi_du = chon_vi_du(b)
    ket_qua, dong = {}, []
    for _, v in vi_du.iterrows():
        for ten_mh, h in ham.items():
            nhan, p, w = giai_thich_lime(h, v["dau_vao"])
            ket_qua[(v["review_id"], ten_mh)] = (nhan, p, w)
            dong.append({"review_id": v["review_id"], "so_sao": v["score"], "tieu_de": v["summary"],
                         "noi_dung": v["text"], "mo_hinh": ten_mh, "du_doan": nhan,
                         **{f"xs_{n}": float(x) for n, x in zip(NHAN, p)},
                         "tu_lime": "; ".join(f"{t} {x:+.3f}" for t, x in w)})
            ghi(f"[{v['score']} sao] {ten_mh} -> {nhan} {p.max():.2f}: {dong[-1]['tu_lime']}")
    pd.DataFrame(dong).to_csv(RA / "lime_vi_du.csv", index=False, encoding="utf-8")
    ve_lime(vi_du, ket_qua)

    mau = b[(b["chia_ngau_nhien"] == "test") & b["so_tu"].between(20, 80)].sample(30, random_state=SEED)
    od = pd.DataFrame([{"mo_hinh": t, "jaccard_top5": on_dinh_lime(h, x)}
                       for x in mau["dau_vao"] for t, h in ham.items()])
    od.to_csv(RA / "on_dinh_lime.csv", index=False, encoding="utf-8")
    ghi("độ ổn định LIME (Jaccard top 5, 2 seed, 30 câu):", od.groupby("mo_hinh")["jaccard_top5"].mean().round(3).to_dict())


if __name__ == "__main__":
    chay()
