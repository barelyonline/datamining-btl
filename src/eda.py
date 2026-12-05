"""Bước 1b: khám phá dữ liệu (EDA). Chỉ mô tả, không sửa dữ liệu.

Số đếm cơ bản tính trên bản gốc. Các thống kê về văn bản tính trên bản đã bỏ
trùng (theo KHOA_TRUNG), vì một đánh giá lặp cho nhiều sản phẩm sẽ bị đếm nhiều
lần. Kết quả: bảng CSV và hình PNG trong outputs/eda.

Chạy (sau src.parse):  python -m src.eda
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from .config import (FILE_BANG, KHOA_TRUNG, MAU_NHAN, NHAN, SEED, TEN_NHAN,
                     THU_MUC_KET_QUA, TU_DUNG, nhan_tu_so_sao)

RA = THU_MUC_KET_QUA / "eda"
XANH, MUC, MUC_PHU, LUOI = "#2a78d6", "#0b0b0b", "#52514e", "#e1e0d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": MUC_PHU, "xtick.color": MUC_PHU, "ytick.color": MUC_PHU,
    "axes.grid": True, "grid.color": LUOI, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def so_viet(x, le=0):
    """Số kiểu Việt Nam: 1.234,5"""
    return f"{x:,.{le}f}".translate(str.maketrans(",.", ".,"))


def lam_gon(van_ban):
    """Làm gọn tối thiểu cho thống kê: bỏ thẻ HTML, chữ thường. Làm sạch thật ở Bước 2."""
    return van_ban.str.replace(r"<[^>]+>", " ", regex=True).str.lower()


def chuan_bi(bang):
    bang = bang.copy()
    bang["nhan"] = nhan_tu_so_sao(bang["score"])
    bang["nam"] = bang["time"].dt.year
    bang["so_tu"] = lam_gon(bang["text"]).str.count(r"[a-z0-9']+")
    bang["so_dg_nguoi_dung"] = bang.groupby("user_id")["user_id"].transform("size")
    bang["ty_le_huu_ich"] = np.where(bang["helpful_total"] > 0,
                                     bang["helpful_yes"] / bang["helpful_total"].clip(lower=1), np.nan)
    return bang


def tong_quan(goc, gon):
    dong = {
        "Số đánh giá (gốc)": len(goc),
        "Người dùng": goc["user_id"].nunique(),
        "Sản phẩm": goc["product_id"].nunique(),
        "Từ ngày": goc["time"].min().date(),
        "Đến ngày": goc["time"].max().date(),
        "Dòng trùng ở mọi cột trừ mã đánh giá": int(goc.drop(columns="review_id").duplicated().sum()),
        "Dòng trùng theo người dùng, thời gian, tiêu đề, nội dung": len(goc) - len(gon),
        "Số đánh giá sau khi bỏ trùng": len(gon),
        "Nội dung giống nhau nhưng số sao khác": int(
            gon.groupby("text")["score"].nunique().gt(1).sum()),
        "Đánh giá có thẻ HTML": int(gon["text"].str.contains("<", regex=False).sum()),
        "Số người thấy hữu ích lớn hơn số người bình chọn": int(
            (goc["helpful_yes"] > goc["helpful_total"]).sum()),
    }
    return pd.DataFrame({"muc": dong.keys(), "gia_tri": [str(v) for v in dong.values()]})


def hinh_phan_bo(goc, gon):
    sao = goc["score"].value_counts().sort_index()
    nhan = pd.DataFrame({"gốc": goc["nhan"].value_counts(), "bỏ trùng": gon["nhan"].value_counts()}).loc[list(NHAN)]
    bang = nhan.assign(**{f"% {c}": 100 * nhan[c] / nhan[c].sum() for c in nhan.columns})

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [5, 3]})
    a.bar(sao.index, sao.values, color=XANH, width=0.7)
    for x, y in sao.items():
        a.text(x, y, so_viet(y), ha="center", va="bottom", fontsize=8, color=MUC_PHU)
    a.set(xlabel="Số sao", ylabel="Số đánh giá (bản gốc)", title="Phân bố số sao")
    a.yaxis.set_major_formatter(lambda v, _: so_viet(v))
    pt = bang["% bỏ trùng"]
    b.bar([TEN_NHAN[n] for n in NHAN], pt.values, color=[MAU_NHAN[n] for n in NHAN], width=0.6)
    for i, v in enumerate(pt.values):
        b.text(i, v, f"{so_viet(v, 1)}%", ha="center", va="bottom", fontsize=9, color=MUC)
    b.set(ylabel="% số đánh giá (bỏ trùng)", title="Ba nhãn của đề", ylim=(0, 90))
    fig.savefig(RA / "h1_phan_bo_nhan.png")
    plt.close(fig)
    return sao.rename("so_danh_gia").reset_index(), bang.reset_index(names="nhan")


def hinh_do_dai(gon):
    mo_ta = gon.groupby("nhan")["so_tu"].describe(percentiles=[.25, .5, .75, .95]).loc[list(NHAN)]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    du_lieu = [gon.loc[gon["nhan"] == n, "so_tu"].clip(lower=1) for n in NHAN]
    hop = ax.boxplot(du_lieu, tick_labels=[TEN_NHAN[n] for n in NHAN], showfliers=False,
                     patch_artist=True, widths=0.5, medianprops={"color": MUC, "linewidth": 1.5})
    for p, n in zip(hop["boxes"], NHAN):
        p.set(facecolor=MAU_NHAN[n], alpha=0.75, edgecolor=MUC_PHU)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: so_viet(v))
    ax.set(ylabel="Số từ mỗi đánh giá (thang log)", title="Độ dài nội dung theo nhãn (không vẽ điểm ngoại biên)")
    fig.savefig(RA / "h2_do_dai.png")
    plt.close(fig)
    return mo_ta.reset_index()


def hinh_theo_nam(gon):
    dem = pd.crosstab(gon["nam"], gon["nhan"])[list(NHAN)]
    ty_le = 100 * dem.div(dem.sum(axis=1), axis=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(dem.index, dem.sum(axis=1), color=XANH, marker="o", markersize=4, linewidth=2)
    a.set(title="Số đánh giá mỗi năm (bỏ trùng)", xlabel="Năm")
    a.yaxis.set_major_formatter(lambda v, _: so_viet(v))
    giu = dem.sum(axis=1) >= 500                       # năm quá ít đánh giá thì tỷ lệ không ổn định
    for n in NHAN:
        b.plot(ty_le.index[giu], ty_le.loc[giu, n], color=MAU_NHAN[n], marker="o", markersize=4,
               linewidth=2, label=TEN_NHAN[n])
    b.set(title="Tỷ lệ nhãn theo năm, năm có ≥ 500 đánh giá", xlabel="Năm", ylabel="%")
    b.legend(loc="center right")
    fig.savefig(RA / "h3_theo_nam.png")
    plt.close(fig)
    return dem.assign(tong=dem.sum(axis=1), **{f"%_{n}": ty_le[n] for n in NHAN}).reset_index()


def hinh_huu_ich(gon):
    co_binh_chon = gon[gon["helpful_total"] > 0]
    bang = co_binh_chon.groupby("score").agg(
        so_danh_gia=("score", "size"), ty_le_huu_ich_tb=("ty_le_huu_ich", "mean"),
        so_binh_chon_trung_vi=("helpful_total", "median"))
    bang["%_co_binh_chon"] = 100 * bang["so_danh_gia"] / gon["score"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(bang.index, 100 * bang["ty_le_huu_ich_tb"], color=XANH, width=0.6)
    for x, y in (100 * bang["ty_le_huu_ich_tb"]).items():
        ax.text(x, y, f"{so_viet(y, 0)}%", ha="center", va="bottom", fontsize=9, color=MUC)
    ax.set(xlabel="Số sao", ylabel="% bình chọn «hữu ích»", ylim=(0, 100),
           title="Mức được coi là hữu ích theo số sao (đánh giá có bình chọn)")
    fig.savefig(RA / "h4_huu_ich.png")
    plt.close(fig)
    return bang.reset_index()


def hinh_tuong_quan(gon):
    cot = {"so_sao": "score", "so_tu": "so_tu", "so_binh_chon": "helpful_total",
           "ty_le_huu_ich": "ty_le_huu_ich", "so_dg_nguoi_dung": "so_dg_nguoi_dung", "nam": "nam"}
    ten = {"so_sao": "Số sao", "so_tu": "Số từ", "so_binh_chon": "Số bình chọn",
           "ty_le_huu_ich": "Tỷ lệ hữu ích", "so_dg_nguoi_dung": "Số ĐG của người viết", "nam": "Năm"}
    tq = gon[list(cot.values())].set_axis(list(cot), axis=1).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ve = np.where(np.eye(len(tq), dtype=bool), np.nan, tq.values)   # đường chéo luôn bằng 1, để xám
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("#f0efec")
    anh = ax.imshow(ve, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(tq)), [ten[c] for c in tq.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(tq)), [ten[c] for c in tq.index])
    ax.grid(False)
    for i in range(len(tq)):
        for j in range(len(tq)):
            v = tq.values[i, j]
            ax.text(j, i, so_viet(v, 2), ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 and i != j else MUC)
    thanh = fig.colorbar(anh, ax=ax, shrink=0.8, label="Hệ số Spearman")
    thanh.ax.yaxis.set_major_formatter(lambda v, _: so_viet(v, 1))
    ax.set_title("Tương quan giữa các thuộc tính số (bỏ trùng)")
    fig.savefig(RA / "h5_tuong_quan.png")
    plt.close(fig)
    return tq.reset_index(names="cot")


def ngram_dac_trung(gon, so_mau=25_000, top=12, ty_le_toi_thieu=0.004):
    """Cụm 2 từ đặc trưng của mỗi nhãn: tỷ lệ xuất hiện trong nhãn so với hai nhãn còn lại
    (log, có làm trơn). Lấy mẫu đều mỗi nhãn.

    Cụm được ghép trên văn bản còn nguyên từ dừng (bỏ từ dừng trước sẽ ghép sai, ví dụ
    "cannot be returned" thành "cannot returned"); sau đó bỏ cụm mà cả hai từ đều là từ
    dừng. Chỉ xét cụm có mặt trong ít nhất 0,4% đánh giá của nhãn để tránh cụm quá hiếm."""
    so_mau = min(so_mau, int(gon["nhan"].value_counts().min()))   # trung lập chỉ khoảng 29.800
    mau = gon.groupby("nhan", group_keys=False).sample(n=so_mau, random_state=SEED)
    dem_vec = CountVectorizer(ngram_range=(2, 2), min_df=30,
                              token_pattern=r"(?u)\b[a-z][a-z']+\b", binary=True)
    X = dem_vec.fit_transform(lam_gon(mau["text"]))
    tu = np.array(dem_vec.get_feature_names_out())
    tu_dung = set(TU_DUNG) | {"it's", "i'm", "i've", "don't", "that's", "i'd", "you'll", "they're"}
    hop_le = np.array([not all(w in tu_dung for w in c.split()) for c in tu])
    dong = []
    for n in NHAN:
        o = (mau["nhan"] == n).to_numpy()
        trong = np.asarray(X[o].sum(axis=0)).ravel()
        ngoai = np.asarray(X[~o].sum(axis=0)).ravel()
        diem = np.log((trong + 1) / (o.sum() + 1)) - np.log((ngoai + 1) / ((~o).sum() + 1))
        diem[~hop_le | (trong < ty_le_toi_thieu * o.sum())] = -np.inf
        for i in np.argsort(-diem)[:top]:
            dong.append({"nhan": n, "cum_tu": tu[i], "%_trong_nhan": 100 * trong[i] / o.sum(),
                         "%_nhan_khac": 100 * ngoai[i] / (~o).sum(), "log_ti_le": diem[i]})
    bang = pd.DataFrame(dong)

    fig, truc = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, n in zip(truc, NHAN):
        d = bang[bang["nhan"] == n].iloc[::-1]
        ax.barh(d["cum_tu"], d["%_trong_nhan"], color=MAU_NHAN[n], height=0.65)
        ax.set(title=TEN_NHAN[n], xlabel="% đánh giá trong nhãn có cụm này")
        ax.xaxis.set_major_formatter(lambda v, _: so_viet(v, 1))
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(f"Cụm 2 từ đặc trưng nhất của mỗi nhãn (mẫu {so_viet(so_mau)} đánh giá mỗi nhãn)", y=1.02)
    fig.tight_layout()
    fig.savefig(RA / "h6_ngram.png")
    plt.close(fig)
    return bang


def nguoi_dung(goc, gon):
    dem = gon["user_id"].value_counts()
    nguong = [1, 2, 5, 10, 50]
    bang = pd.DataFrame([{
        "so_danh_gia_toi_thieu": k, "so_nguoi_dung": int((dem >= k).sum()),
        "%_nguoi_dung": 100 * (dem >= k).mean(),
        "%_danh_gia": 100 * dem[dem >= k].sum() / len(gon)} for k in nguong])
    lech = gon.groupby("user_id")["nhan"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    bang.attrs["nguoi_viet_nhieu_nhat"] = int(dem.iloc[0])
    bang.attrs["nguoi_≥10_dg_chi_mot_nhan_%"] = float(100 * (lech[dem[dem >= 10].index] == 1).mean())
    return bang


def chay():
    RA.mkdir(parents=True, exist_ok=True)
    goc = chuan_bi(pd.read_parquet(FILE_BANG))
    gon = goc.drop_duplicates(KHOA_TRUNG).reset_index(drop=True)
    gon["so_dg_nguoi_dung"] = gon.groupby("user_id")["user_id"].transform("size")

    ket_qua = {
        "tong_quan": tong_quan(goc, gon),
        "do_dai": hinh_do_dai(gon),
        "theo_nam": hinh_theo_nam(gon),
        "huu_ich": hinh_huu_ich(gon),
        "tuong_quan": hinh_tuong_quan(gon),
        "ngram": ngram_dac_trung(gon),
        "nguoi_dung": nguoi_dung(goc, gon),
    }
    ket_qua["so_sao"], ket_qua["nhan"] = hinh_phan_bo(goc, gon)
    for ten, bang in ket_qua.items():
        bang.to_csv(RA / f"{ten}.csv", index=False, encoding="utf-8")
    return ket_qua


if __name__ == "__main__":
    kq = chay()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for ten, bang in kq.items():
            print(f"\n=== {ten}")
            print(bang.round(3).to_string(index=False))
            if bang.attrs:
                print(bang.attrs)
    print(f"\nĐã lưu bảng và hình vào {RA}")
