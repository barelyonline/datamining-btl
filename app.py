"""Ứng dụng Streamlit: phân tích cảm xúc đánh giá và cảnh báo bình luận tiêu cực.

Chạy (trong thư mục code):  streamlit run app.py
"""
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import MAU_NHAN, NHAN, TEN_NHAN, THU_MUC_MO_HINH
from src.giai_thich import giai_thich_lime, ham_xs_svm
from src.preprocess import lam_sach

GOC = Path(__file__).parent
KQ = GOC / "outputs"
FILE_MAU = GOC / "data_mau" / "danh_gia_moi.csv"
VI_DU = {
    "Khen": ("Best snack ever!", "My kids love these crackers. Crunchy, not too salty and the price is great. "
             "Will definitely buy again."),
    "Chê": ("Very disappointed", "The bag arrived stale and the taste was awful. I threw the whole box away "
            "and will not order this again."),
    "Trung lập": ("It's ok", "The flavor is decent but nothing special. A bit too sweet for me, "
                  "though my husband likes it. Not bad, not great."),
}

st.set_page_config(page_title="Cảm xúc đánh giá Amazon", page_icon="💬", layout="wide")


# ---------------------------------------------------------------- mô hình
@st.cache_resource(show_spinner="Đang nạp Linear SVM…")
def nap_svm():
    import joblib
    return ham_xs_svm(joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib"))


@st.cache_resource(show_spinner="Đang nạp Bi-LSTM…")
def nap_bilstm():
    """Bi-LSTM cần PyTorch; nếu máy không có thì app chỉ dùng Linear SVM."""
    try:
        from src.giai_thich import ham_xs_bilstm
        return ham_xs_bilstm()
    except Exception:                                   # thiếu torch hoặc thiếu file mô hình
        return None


def cac_mo_hinh():
    mh = {"Linear SVM (TF-IDF)": nap_svm}
    import importlib.util
    if (THU_MUC_MO_HINH / "bilstm.pt").exists() and importlib.util.find_spec("torch"):   # bản trên mạng không cài torch
        mh["Bi-LSTM"] = nap_bilstm
    return mh


def lam_sach_lo(tieu_de, noi_dung):
    """Làm sạch đúng như lúc học: tiêu đề + nội dung."""
    return (lam_sach(pd.Series(tieu_de, dtype="object").fillna("").astype(str)) + " "
            + lam_sach(pd.Series(noi_dung, dtype="object").fillna("").astype(str))).str.strip()


def du_doan(ham, van_ban_sach):
    p = ham(list(van_ban_sach))
    return np.array(NHAN)[p.argmax(1)], p


def nhan_mau(nhan, cu=False):
    mau = MAU_NHAN[nhan]
    co = "1.25rem" if cu else "0.9rem"
    return (f"<span style='background:{mau};color:white;padding:2px 10px;border-radius:12px;"
            f"font-weight:600;font-size:{co}'>{TEN_NHAN[nhan]}</span>")


def to_mau_tu(van_ban, trong_so, nhan):
    """Tô nền các từ theo trọng số LIME: màu nhãn nếu ủng hộ, xám nếu phản đối."""
    w = dict(trong_so)
    lon = max([abs(x) for x in w.values()] or [1])
    mau = MAU_NHAN[nhan].lstrip("#")
    r, g, b = (int(mau[i:i + 2], 16) for i in (0, 2, 4))
    ra = []
    for t in van_ban.split():
        x = w.get(t, 0.0)
        if x > 0:
            nen = f"rgba({r},{g},{b},{0.15 + 0.7 * x / lon:.2f})"
        elif x < 0:
            nen = f"rgba(120,120,120,{0.15 + 0.5 * -x / lon:.2f})"
        else:
            ra.append(html.escape(t))
            continue
        ra.append(f"<span style='background:{nen};padding:1px 3px;border-radius:4px' "
                  f"title='{x:+.3f}'>{html.escape(t)}</span>")
    return "<div style='line-height:2.1;font-size:1.02rem'>" + " ".join(ra) + "</div>"


# ---------------------------------------------------------------- trang 1
def trang_mot_danh_gia():
    st.title("Phân tích một đánh giá")
    st.caption("Mô hình học trên Amazon Fine Food Reviews (tiếng Anh). Nhãn: 1–2 sao tiêu cực, "
               "3 sao trung lập, 4–5 sao tích cực.")
    cot = st.columns(len(VI_DU) + 1)
    cot[0].write("Ví dụ:")
    for c, (ten, (td, nd)) in zip(cot[1:], VI_DU.items()):
        if c.button(ten, use_container_width=True):
            st.session_state["td"], st.session_state["nd"] = td, nd
    tieu_de = st.text_input("Tiêu đề đánh giá", key="td", placeholder="Ví dụ: Not what I expected")
    noi_dung = st.text_area("Nội dung đánh giá", key="nd", height=140,
                            placeholder="Viết hoặc dán nội dung đánh giá bằng tiếng Anh…")
    c1, c2 = st.columns([2, 1])
    ten_mh = c1.radio("Mô hình", list(cac_mo_hinh()), horizontal=True)
    lime = c2.checkbox("Giải thích bằng LIME", value=True)
    if not st.button("Phân tích", type="primary"):
        return
    sach = lam_sach_lo([tieu_de], [noi_dung]).iloc[0]
    if not sach:
        st.warning("Chưa có nội dung để phân tích (hoặc chỉ toàn ký hiệu). Hãy nhập tiêu đề hoặc nội dung.")
        return
    ham = cac_mo_hinh()[ten_mh]()
    if ham is None:
        st.error("Không nạp được Bi-LSTM (máy chưa cài PyTorch). Hãy chọn Linear SVM.")
        return
    nhan, p = du_doan(ham, [sach])
    nhan, p = nhan[0], p[0]
    st.markdown(f"**Kết quả:** {nhan_mau(nhan, True)}", unsafe_allow_html=True)
    if nhan == "tieu_cuc":
        st.error("⚠️ Đánh giá tiêu cực: nên chuyển cho bộ phận chăm sóc khách hàng.")
    bang = pd.DataFrame({"Nhãn": [TEN_NHAN[n] for n in NHAN], "Điểm": p})
    hinh = px.bar(bang, x="Điểm", y="Nhãn", orientation="h", color="Nhãn", range_x=[0, 1], height=190,
                  color_discrete_map={TEN_NHAN[n]: MAU_NHAN[n] for n in NHAN}, text_auto=".2f")
    hinh.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None)
    st.plotly_chart(hinh, use_container_width=True)
    st.caption("Điểm = softmax của đầu ra mô hình, dùng để so sánh giữa ba nhãn; với Linear SVM "
               "đây không phải xác suất đã hiệu chỉnh.")
    if lime:
        with st.spinner("LIME đang thử bỏ bớt từ để xem từ nào ảnh hưởng…"):
            _, _, w = giai_thich_lime(ham, sach, so_tu=10, so_mau=1000)
        st.subheader("Từ ảnh hưởng tới kết quả")
        st.markdown(to_mau_tu(sach, w, nhan), unsafe_allow_html=True)
        st.caption(f"Nền màu: từ đẩy về «{TEN_NHAN[nhan]}»; nền xám: từ kéo ra xa. Đậm hơn = ảnh hưởng mạnh hơn. "
                   "Văn bản hiển thị là bản đã làm sạch (chữ thường, mở rộng viết tắt, biểu tượng → chữ).")
        tw = pd.DataFrame(w, columns=["Từ", "Trọng số LIME"])
        st.dataframe(tw, hide_index=True, use_container_width=False)
    with st.expander("Văn bản sau làm sạch"):
        st.code(sach, language=None)


# ---------------------------------------------------------------- trang 2
@st.cache_data(show_spinner=False)
def doc_mau():
    return pd.read_csv(FILE_MAU)


@st.cache_data(show_spinner="Đang quét bình luận…")
def quet(bang, cot_td, cot_nd, ten_mh):
    ham = cac_mo_hinh()[ten_mh]()
    td = bang[cot_td] if cot_td else pd.Series([""] * len(bang), index=bang.index)
    sach = lam_sach_lo(td.tolist(), bang[cot_nd].tolist())
    nhan, p = du_doan(ham, sach)
    ra = bang.copy()
    ra["du_doan"] = nhan
    for i, n in enumerate(NHAN):
        ra[f"diem_{n}"] = p[:, i]
    ra.loc[sach.values == "", "du_doan"] = "trung_lap"              # câu rỗng: không cảnh báo
    return ra


def trang_dashboard():
    st.title("Dashboard cảnh báo bình luận tiêu cực")
    nguon = st.radio("Nguồn bình luận", ["Luồng mẫu: 500 đánh giá mới (năm 2012)", "Tải lên file CSV"],
                     horizontal=True)
    if nguon.startswith("Luồng"):
        bang = doc_mau()
        n = st.slider("Số bình luận mới nhất cần quét", 50, len(bang), 200, step=50)
        bang = bang.tail(n).reset_index(drop=True)
        cot_td, cot_nd = "tieu_de", "noi_dung"
    else:
        tep = st.file_uploader("File CSV (UTF-8), mỗi dòng một bình luận", type="csv")
        if tep is None:
            st.info("Cần ít nhất một cột nội dung. Có thể thêm cột tiêu đề, mã sản phẩm, số sao.")
            return
        bang = pd.read_csv(tep)
        cot = list(bang.columns)
        c1, c2 = st.columns(2)
        cot_nd = c1.selectbox("Cột nội dung", cot, index=next((i for i, c in enumerate(cot)
                                                              if c.lower() in ("noi_dung", "text", "content", "review")), 0))
        cot_td = c2.selectbox("Cột tiêu đề (không bắt buộc)", ["(không có)"] + cot,
                              index=1 + next((i for i, c in enumerate(cot)
                                              if c.lower() in ("tieu_de", "summary", "title")), -1))
        cot_td = None if cot_td == "(không có)" else cot_td
    ten_mh = st.radio("Mô hình", list(cac_mo_hinh()), horizontal=True, key="mh_dash")
    if cac_mo_hinh()[ten_mh]() is None:
        st.error("Không nạp được Bi-LSTM (máy chưa cài PyTorch). Hãy chọn Linear SVM.")
        return
    kq = quet(bang, cot_td, cot_nd, ten_mh)

    dem = kq["du_doan"].value_counts().reindex(list(NHAN), fill_value=0)
    m = st.columns(4)
    m[0].metric("Bình luận đã quét", f"{len(kq):,}".replace(",", "."))
    m[1].metric(f"Tiêu cực ({dem['tieu_cuc'] / len(kq) * 100:.1f}%)".replace(".", ","), int(dem["tieu_cuc"]))
    m[2].metric("Trung lập", int(dem["trung_lap"]))
    m[3].metric("Tích cực", int(dem["tich_cuc"]))

    c1, c2 = st.columns([1, 2])
    bd = pd.DataFrame({"Nhãn": [TEN_NHAN[n] for n in NHAN], "Số bình luận": dem.values})
    h = px.bar(bd, x="Nhãn", y="Số bình luận", color="Nhãn", height=300, text_auto=True,
               color_discrete_map={TEN_NHAN[n]: MAU_NHAN[n] for n in NHAN})
    h.update_layout(showlegend=False, margin=dict(l=0, r=0, t=30, b=0), title="Phân bố nhãn dự đoán")
    c1.plotly_chart(h, use_container_width=True)
    if "thoi_gian" in kq:
        t = kq.assign(thang=pd.to_datetime(kq["thoi_gian"]).dt.to_period("M").astype(str),
                      Nhãn=kq["du_doan"].map(TEN_NHAN)).groupby(["thang", "Nhãn"]).size().reset_index(name="Số")
        h2 = px.bar(t, x="thang", y="Số", color="Nhãn", height=300,
                    color_discrete_map={TEN_NHAN[n]: MAU_NHAN[n] for n in NHAN})
        h2.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Theo tháng", xaxis_title=None, xaxis_type="category",
                         legend_title=None)
        c2.plotly_chart(h2, use_container_width=True)

    st.subheader("🚨 Cần xử lý")
    nguong = st.slider("Chỉ cảnh báo khi điểm tiêu cực từ", 0.3, 0.95, 0.5, 0.05)
    canh_bao = kq[(kq["du_doan"] == "tieu_cuc") & (kq["diem_tieu_cuc"] >= nguong)].sort_values(
        "diem_tieu_cuc", ascending=False)
    canh_bao = canh_bao.assign(muc_do=np.where(canh_bao["diem_tieu_cuc"] >= 0.8, "Khẩn", "Theo dõi"))
    st.write(f"**{len(canh_bao)}** bình luận tiêu cực vượt ngưỡng "
             f"({(canh_bao['muc_do'] == 'Khẩn').sum()} khẩn: điểm từ 0,8).")
    hien = [c for c in ("muc_do", "diem_tieu_cuc", "thoi_gian", "ma_san_pham", "so_sao", cot_td, cot_nd)
            if c and c in canh_bao]
    st.dataframe(canh_bao[hien], hide_index=True, use_container_width=True, height=380,
                 column_config={"muc_do": "Mức độ",
                                "diem_tieu_cuc": st.column_config.ProgressColumn("Điểm tiêu cực", min_value=0,
                                                                                 max_value=1, format="%.2f"),
                                "thoi_gian": "Ngày", "ma_san_pham": "Sản phẩm", "so_sao": "Số sao",
                                cot_td or "_": "Tiêu đề", cot_nd: st.column_config.TextColumn("Nội dung", width="large")})
    st.download_button("Tải danh sách cảnh báo (CSV)", canh_bao[hien].to_csv(index=False).encode("utf-8-sig"),
                       "canh_bao_tieu_cuc.csv", "text/csv")
    if "ma_san_pham" in canh_bao and len(canh_bao):
        top = canh_bao["ma_san_pham"].value_counts().head(5)
        if top.max() > 1:
            st.caption("Sản phẩm bị cảnh báo nhiều lần: " + ", ".join(f"{k} ({v})" for k, v in top.items() if v > 1))

    if "so_sao" in kq:
        with st.expander("Đối chiếu với số sao thật (chỉ có ở dữ liệu mẫu)"):
            that = kq["so_sao"].map(lambda s: "tieu_cuc" if s <= 2 else "trung_lap" if s == 3 else "tich_cuc")
            from sklearn.metrics import f1_score
            st.write(f"Macro-F1 trên lô này: **{f1_score(that, kq['du_doan'], average='macro'):.3f}**".replace(".", ","))
            ct = pd.crosstab(that.map(TEN_NHAN).rename("Thực tế"), kq["du_doan"].map(TEN_NHAN).rename("Dự đoán"))
            st.dataframe(ct)
            bo_sot = int(((that == "tieu_cuc") & (kq["du_doan"] != "tieu_cuc")).sum())
            st.caption(f"Bỏ sót {bo_sot} bình luận 1–2 sao (không bị cảnh báo).")


# ---------------------------------------------------------------- trang 3
TEN_COT = {"mo_hinh": "Mô hình", "macro_f1": "Macro-F1", "accuracy": "Độ chính xác",
           "f1_tieu_cuc": "F1 tiêu cực", "f1_trung_lap": "F1 trung lập", "f1_tich_cuc": "F1 tích cực",
           "giay_hoc": "Giây học", "ms_moi_1000_danh_gia": "ms / 1000 đánh giá"}


def trang_so_sanh():
    st.title("So sánh mô hình")
    st.caption("Tập test của cách chia ngẫu nhiên (78.594 đánh giá), tham số chọn bằng CV 5 lớp trên train. "
               "Bi-LSTM chọn cấu hình theo val.")
    kq = pd.read_csv(KQ / "danh_gia" / "ket_qua_test.csv").sort_values("macro_f1", ascending=False)
    st.dataframe(kq[list(TEN_COT)].rename(columns=TEN_COT), hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in list(TEN_COT.values())[1:6]}
                 | {"Giây học": st.column_config.NumberColumn(format="%.0f"),
                    "ms / 1000 đánh giá": st.column_config.NumberColumn(format="%.1f")})
    c1, c2 = st.columns(2)
    sd = pd.read_csv(KQ / "danh_gia" / "tong_hop_seed.csv")
    c1.markdown("**Lặp nhiều lần chia ngẫu nhiên**")
    c1.dataframe(sd.rename(columns={"mo_hinh": "Mô hình", "so_lan": "Số lần", "tb": "TB Macro-F1",
                                    "lech": "Độ lệch", "min": "Thấp nhất", "max": "Cao nhất"})
                 .drop(columns="tb_f1_trung_lap"), hide_index=True)
    cc = pd.read_csv(KQ / "danh_gia" / "tong_hop_cach_chia.csv")
    c2.markdown("**Các cách chia khác nhau (Macro-F1)**")
    c2.dataframe(cc.rename(columns={"mo_hinh": "Mô hình"}), hide_index=True)
    for tieu_de, file in (("Ma trận nhầm lẫn", "danh_gia/h8_ma_tran_nham_lan.png"),
                          ("Macro-F1 trên test", "danh_gia/h9_macro_f1_test.png"),
                          ("Linear SVM: n-gram quan trọng nhất", "giai_thich/h10_he_so_svm.png"),
                          ("LIME: Linear SVM và Bi-LSTM trên cùng câu", "giai_thich/h12_lime.png")):
        st.subheader(tieu_de)
        st.image(str(KQ / file))


trang = st.navigation([st.Page(trang_mot_danh_gia, title="Phân tích một đánh giá", icon="🔍", default=True),
                       st.Page(trang_dashboard, title="Dashboard cảnh báo", icon="🚨"),
                       st.Page(trang_so_sanh, title="So sánh mô hình", icon="📊")])
trang.run()
