"""Bước 4a: mô hình cổ điển và tinh chỉnh (chưa đụng tới tập test).

  - Mô hình cơ sở: luôn đoán lớp đông nhất.
  - TF-IDF 1–3 gram (200k đặc trưng): hồi quy logistic, MNB, Linear SVM.
  - Random Forest: không chạy nổi trên 200k đặc trưng thưa, nên tinh chỉnh trên mẫu
    100k dòng với TF-IDF 1–2 gram 20k đặc trưng, rồi học lại trên toàn bộ train.
  - Word2Vec / FastText trung bình: Linear SVM, hồi quy logistic, Random Forest.
  - So sánh cách xử lý lệch nhãn với Linear SVM: không xử lý, trọng số lớp, nhân bản lớp ít.

Chọn tham số bằng GridSearchCV 5 lớp trên train, điểm chính Macro-F1, ghi thêm độ chính xác
và F1 từng lớp. TF-IDF nằm TRONG pipeline nên mỗi lớp CV học từ vựng riêng (không rò rỉ);
kết quả vectorizer được lưu đệm để các tổ hợp tham số khác nhau không học lại.
val chỉ dùng để báo cáo, không dùng để chọn mô hình ở bước này.

Chạy:  python -m src.mo_hinh_co_dien [tfidf|rf|nhung|lech]   (không đối số = tất cả)
"""
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import NHAN, SEED, THU_MUC_KET_QUA, THU_MUC_MO_HINH
from .features import FILE_FT, FILE_W2V, VectorTrungBinh, du_lieu, tao_tfidf

RA = THU_MUC_KET_QUA / "mo_hinh"
DEM = THU_MUC_KET_QUA / "_dem"                    # bộ nhớ đệm vectorizer, xóa sau khi chạy
SO_LOP = 5
CHAM = {"macro_f1": "f1_macro", "accuracy": "accuracy",
        **{f"f1_{n}": make_scorer(f1_score, labels=[n], average="macro") for n in NHAN}}
CV = StratifiedKFold(SO_LOP, shuffle=True, random_state=SEED)


def ghi(*thong_bao):
    print(time.strftime("%H:%M:%S"), *thong_bao, flush=True)


def tfidf_pipe(cuoi, ngram=(1, 3), so=200_000, lay_mau=None, bo_nho=None):
    buoc = [("tfidf", tao_tfidf(ngram, so))]
    if lay_mau is not None:
        buoc.append(("lay_mau", lay_mau))
    buoc.append(("mh", cuoi))
    return Pipeline(buoc, memory=bo_nho)


def tom_tat_val(ten, nhom, mo_hinh, X_val, y_val, giay_hoc, gs=None):
    t = time.perf_counter()
    du_doan = mo_hinh.predict(X_val)
    giay_du_doan = time.perf_counter() - t
    f1 = f1_score(y_val, du_doan, labels=list(NHAN), average=None)
    dong = {"mo_hinh": ten, "nhom": nhom, "macro_f1_val": float(f1.mean()),
            "accuracy_val": accuracy_score(y_val, du_doan),
            **{f"f1_{n}_val": float(v) for n, v in zip(NHAN, f1)},
            "giay_hoc_lai": giay_hoc, "giay_du_doan_val": giay_du_doan}
    if gs is not None:
        i = gs.best_index_
        dong |= {"macro_f1_cv": gs.cv_results_["mean_test_macro_f1"][i],
                 "do_lech_cv": gs.cv_results_["std_test_macro_f1"][i],
                 "tham_so_tot": str({k.split("__")[-1]: v for k, v in gs.best_params_.items()})}
    ghi(f"  {ten}: val macro-F1 {dong['macro_f1_val']:.4f}", dong.get("tham_so_tot", ""))
    return dong


def tinh_chinh(ten, nhom, pipe, luoi, X, y, X_val, y_val, ra_cv, dong_tong, luu=None, n_jobs=1):
    """GridSearchCV 5 lớp, học lại trên toàn train (refit), báo cáo trên val."""
    ghi(f"{ten}: {len(list(__import__('itertools').product(*luoi.values())))} tổ hợp x {SO_LOP} lớp")
    gs = GridSearchCV(pipe, luoi, scoring=CHAM, refit="macro_f1", cv=CV, n_jobs=n_jobs,
                      return_train_score=False, error_score="raise")
    t = time.perf_counter()
    gs.fit(X, y)
    giay = time.perf_counter() - t
    cv = pd.DataFrame(gs.cv_results_)
    cv.insert(0, "mo_hinh", ten)
    ra_cv.append(cv.drop(columns=["params"]))
    dong_tong.append(tom_tat_val(ten, nhom, gs.best_estimator_, X_val, y_val, gs.refit_time_, gs))
    dong_tong[-1]["giay_tong_tinh_chinh"] = giay
    if luu:
        joblib.dump(gs.best_estimator_, THU_MUC_MO_HINH / luu, compress=3)
    return gs


def luu_ket_qua(ten, dong, cv):
    RA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dong).to_csv(RA / f"tom_tat_{ten}.csv", index=False, encoding="utf-8")
    if cv:
        pd.concat(cv, ignore_index=True).to_csv(RA / f"cv_{ten}.csv", index=False, encoding="utf-8")


def chay_tfidf(train, val):
    dong, cv = [], []
    X, y, Xv, yv = train["dau_vao"], train["nhan"], val["dau_vao"], val["nhan"]
    co_so = DummyClassifier(strategy="most_frequent").fit(X, y)
    dong.append(tom_tat_val("Luôn đoán lớp đông nhất", "cơ sở", co_so, Xv, yv, 0.0))

    bo_nho = joblib.Memory(str(DEM / "tfidf"), verbose=0)
    ca = [
        ("MNB (TF-IDF)", "tfidf", MultinomialNB(),
         {"mh__alpha": [0.03, 0.1, 0.3, 1.0], "mh__fit_prior": [True, False]}, "mnb_tfidf.joblib"),
        ("Linear SVM (TF-IDF)", "tfidf", LinearSVC(class_weight="balanced", random_state=SEED),
         {"mh__C": [0.03, 0.1, 0.3]}, "svm_tfidf.joblib"),
        ("Hồi quy logistic (TF-IDF)", "tfidf",
         LogisticRegression(class_weight="balanced", max_iter=300, random_state=SEED),
         {"mh__C": [1.0, 4.0]}, "lr_tfidf.joblib"),
    ]
    for ten, nhom, cuoi, luoi, file in ca:
        tinh_chinh(ten, nhom, tfidf_pipe(cuoi, bo_nho=bo_nho), luoi, X, y, Xv, yv, cv, dong, file)
        luu_ket_qua("tfidf", dong, cv)
    shutil.rmtree(DEM / "tfidf", ignore_errors=True)


def chay_rf(train, val):
    dong, cv = [], []
    mau = train.groupby("nhan", group_keys=False).sample(frac=min(1.0, 100_000 / len(train)), random_state=SEED)
    X, y, Xv, yv = train["dau_vao"], train["nhan"], val["dau_vao"], val["nhan"]
    bo_nho = joblib.Memory(str(DEM / "rf"), verbose=0)
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1,
                                random_state=SEED)
    pipe = tfidf_pipe(rf, ngram=(1, 2), so=20_000, bo_nho=bo_nho)
    luoi = {"mh__max_features": ["sqrt", 0.03], "mh__min_samples_leaf": [1, 3]}
    ghi("Random Forest: tinh chỉnh trên mẫu", len(mau))
    gs = GridSearchCV(pipe, luoi, scoring=CHAM, refit=False, cv=CV, n_jobs=1, error_score="raise")
    gs.fit(mau["dau_vao"], mau["nhan"])
    bang = pd.DataFrame(gs.cv_results_)
    bang.insert(0, "mo_hinh", "Random Forest (TF-IDF)")
    cv.append(bang.drop(columns=["params"]))
    i = int(np.argmax(gs.cv_results_["mean_test_macro_f1"]))
    tot = {k.split("__")[1]: v for k, v in gs.cv_results_["params"][i].items()}
    ghi("  tham số tốt trên mẫu:", tot)
    cuoi = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1,
                                  random_state=SEED, **tot)
    mh = tfidf_pipe(cuoi, ngram=(1, 2), so=20_000)
    t = time.perf_counter()
    mh.fit(X, y)
    giay = time.perf_counter() - t
    dong.append(tom_tat_val("Random Forest (TF-IDF)", "tfidf", mh, Xv, yv, giay))
    dong[-1] |= {"macro_f1_cv": bang["mean_test_macro_f1"][i], "do_lech_cv": bang["std_test_macro_f1"][i],
                 "tham_so_tot": str(tot) + " (tinh chỉnh trên mẫu 100k, học lại trên toàn train)"}
    joblib.dump(mh, THU_MUC_MO_HINH / "rf_tfidf.joblib", compress=3)
    luu_ket_qua("rf", dong, cv)
    shutil.rmtree(DEM / "rf", ignore_errors=True)


def chay_nhung(train, val):
    from gensim.models import FastText, Word2Vec
    dong, cv = [], []
    yv = val["nhan"]
    for ten, file, lop in (("Word2Vec", FILE_W2V, Word2Vec), ("FastText", FILE_FT, FastText)):
        kv = lop.load(str(file)).wv
        bien = VectorTrungBinh(kv)
        t = time.perf_counter()
        X, Xv = bien.transform(train["dau_vao"]), bien.transform(val["dau_vao"])
        ghi(f"{ten}: tạo vector {time.perf_counter() - t:.0f} s", X.shape)
        y = train["nhan"].to_numpy()
        for ten_mh, cuoi, luoi, mau in (
            ("Linear SVM", LinearSVC(class_weight="balanced", random_state=SEED, dual=False),
             {"mh__C": [0.1, 1.0, 10.0]}, False),
            ("Hồi quy logistic", LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED),
             {"mh__C": [0.1, 1.0, 10.0]}, False),
            ("Random Forest", RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=SEED),
             {"mh__max_features": ["sqrt", 0.3], "mh__min_samples_leaf": [1, 3]}, True),
        ):
            pipe = Pipeline([("chuan", StandardScaler()), ("mh", cuoi)])
            if mau:                                   # Random Forest: tinh chỉnh trên mẫu 100k
                chi = np.random.default_rng(SEED).choice(len(y), min(len(y), 100_000), replace=False)
                gs = GridSearchCV(pipe, luoi, scoring=CHAM, refit=False, cv=CV, n_jobs=1)
                gs.fit(X[chi], y[chi])
                i = int(np.argmax(gs.cv_results_["mean_test_macro_f1"]))
                tot = {k.split("__")[1]: v for k, v in gs.cv_results_["params"][i].items()}
                bang = pd.DataFrame(gs.cv_results_)
                bang.insert(0, "mo_hinh", f"{ten_mh} ({ten})")
                cv.append(bang.drop(columns=["params"]))
                mh = Pipeline([("chuan", StandardScaler()),
                               ("mh", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                             n_jobs=-1, random_state=SEED, **tot))])
                t = time.perf_counter()
                mh.fit(X, y)
                dong.append(tom_tat_val(f"{ten_mh} ({ten})", "nhúng", mh, Xv, yv, time.perf_counter() - t))
                dong[-1] |= {"macro_f1_cv": bang["mean_test_macro_f1"][i], "do_lech_cv": bang["std_test_macro_f1"][i],
                             "tham_so_tot": str(tot) + " (tinh chỉnh trên mẫu 100k)"}
                joblib.dump(mh, THU_MUC_MO_HINH / f"{ten.lower()}_rf.joblib", compress=3)
            else:
                gs = tinh_chinh(f"{ten_mh} ({ten})", "nhúng", pipe, luoi, X, y, Xv, yv, cv, dong)
            luu_ket_qua("nhung", dong, cv)


def chay_lech(train, val):
    """Cùng một Linear SVM (C tốt nhất của bước tfidf), ba cách xử lý lệch nhãn.
    Nhân bản chỉ làm trên phần học của từng lớp CV (imblearn bỏ qua khi dự đoán)."""
    dong, cv = [], []
    X, y, Xv, yv = train["dau_vao"], train["nhan"], val["dau_vao"], val["nhan"]
    tt = pd.read_csv(RA / "tom_tat_tfidf.csv")
    c_tot = eval(tt.loc[tt["mo_hinh"] == "Linear SVM (TF-IDF)", "tham_so_tot"].iloc[0])["C"]
    ghi("Xử lý lệch nhãn với Linear SVM, C =", c_tot)
    bo_nho = joblib.Memory(str(DEM / "lech"), verbose=0)
    for ten, cuoi, lay_mau in (
        ("Không xử lý", LinearSVC(C=c_tot, random_state=SEED), None),
        ("Trọng số lớp", LinearSVC(C=c_tot, class_weight="balanced", random_state=SEED), None),
        ("Nhân bản lớp ít", LinearSVC(C=c_tot, random_state=SEED), RandomOverSampler(random_state=SEED)),
    ):
        tinh_chinh(f"Linear SVM, {ten.lower()}", "lệch nhãn",
                   tfidf_pipe(cuoi, lay_mau=lay_mau, bo_nho=bo_nho), {}, X, y, Xv, yv, cv, dong)
        luu_ket_qua("lech_nhan", dong, cv)
    shutil.rmtree(DEM / "lech", ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    THU_MUC_MO_HINH.mkdir(parents=True, exist_ok=True)
    phan = sys.argv[1:] or ["tfidf", "rf", "nhung", "lech"]
    train, val = du_lieu()
    if "MH_THU" in __import__("os").environ:          # chạy thử nhanh trên mẫu nhỏ
        train, val = train.sample(4000, random_state=1), val.sample(1500, random_state=1)
        RA = RA.with_name("mo_hinh_thu")
    ghi("train", len(train), "val", len(val))
    cac = {"tfidf": chay_tfidf, "rf": chay_rf, "nhung": chay_nhung, "lech": chay_lech}
    for p in phan:
        ghi("=== phần", p)
        cac[p](train, val)
    ghi("xong")
