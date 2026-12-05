"""Bước 4b: Bi-LSTM (PyTorch, GPU).

Embedding khởi tạo từ Word2Vec (học trên train), sau đó được tinh chỉnh cùng mạng.
Hàm mất mát có trọng số lớp. Lưới nhỏ trên val: số đơn vị ẩn, dropout, độ dài tối đa.
Mỗi tổ hợp dừng sớm theo Macro-F1 trên val. Tập test chưa dùng.

Chạy:  python -m src.bilstm
"""
import itertools
import sys
import time

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .config import NHAN, SEED, THU_MUC_KET_QUA, THU_MUC_MO_HINH
from .features import FILE_W2V, du_lieu

RA = THU_MUC_KET_QUA / "mo_hinh"
FILE_MH = THU_MUC_MO_HINH / ("bilstm_thu.pt" if "BL_THU" in __import__("os").environ else "bilstm.pt")
LUOI = {"an": [64, 128], "dropout": [0.3, 0.5], "do_dai": [100, 200]}
SO_EPOCH, KIEN_NHAN, BATCH, LR = 10, 2, 256, 1e-3
CHI_SO = {n: i for i, n in enumerate(NHAN)}


def ghi(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ma_hoa(van_ban, tu_dien, do_dai):
    """Chuỗi chỉ số từ (0 = đệm, 1 = từ lạ), cắt ở do_dai từ đầu; trả về (ma trận, độ dài thật)."""
    X = np.zeros((len(van_ban), do_dai), dtype=np.int64)
    do = np.zeros(len(van_ban), dtype=np.int64)
    for i, s in enumerate(van_ban):
        ids = [tu_dien.get(w, 1) for w in s.split()[:do_dai]] or [1]
        X[i, :len(ids)] = ids
        do[i] = len(ids)
    return X, do


class BiLSTM(nn.Module):
    def __init__(self, ma_tran_nhung, an, dropout):
        super().__init__()
        self.nhung = nn.Embedding.from_pretrained(torch.tensor(ma_tran_nhung), freeze=False, padding_idx=0)
        self.lstm = nn.LSTM(ma_tran_nhung.shape[1], an, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.ra = nn.Linear(2 * an, len(NHAN))

    def forward(self, x, do):
        goi = pack_padded_sequence(self.drop(self.nhung(x)), do.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(goi)
        return self.ra(self.drop(torch.cat([h[0], h[1]], dim=1)))


def du_doan(mh, X, do, may):
    mh.eval()
    ra = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            x = torch.from_numpy(X[i:i + 1024]).to(may)
            ra.append(mh(x, torch.from_numpy(do[i:i + 1024])).argmax(1).cpu())
    return torch.cat(ra).numpy()


def huan_luyen(cau_hinh, nhung, Xtr, dotr, ytr, Xva, dova, yva, may):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    mh = BiLSTM(nhung, cau_hinh["an"], cau_hinh["dropout"]).to(may)
    dem = np.bincount(ytr, minlength=len(NHAN))
    trong_so = torch.tensor(len(ytr) / (len(NHAN) * dem), dtype=torch.float32, device=may)
    mat = nn.CrossEntropyLoss(weight=trong_so)
    opt = torch.optim.Adam(mh.parameters(), lr=LR)
    tot, tot_state, chua_tang, lich_su = -1.0, None, 0, []
    ytr_t = torch.from_numpy(ytr)
    for e in range(1, SO_EPOCH + 1):
        mh.train()
        t = time.perf_counter()
        thu_tu = np.random.permutation(len(ytr))
        tong = 0.0
        for i in range(0, len(thu_tu), BATCH):
            b = thu_tu[i:i + BATCH]
            opt.zero_grad()
            mat_mat = mat(mh(torch.from_numpy(Xtr[b]).to(may), torch.from_numpy(dotr[b])),
                          ytr_t[b].to(may))
            mat_mat.backward()
            nn.utils.clip_grad_norm_(mh.parameters(), 1.0)
            opt.step()
            tong += mat_mat.item() * len(b)
        f1 = f1_score(yva, du_doan(mh, Xva, dova, may), average="macro")
        lich_su.append({"epoch": e, "mat_mat_train": tong / len(ytr), "macro_f1_val": f1,
                        "giay": time.perf_counter() - t})
        ghi(f"    epoch {e}: loss {tong / len(ytr):.4f}, val macro-F1 {f1:.4f}")
        if f1 > tot:
            tot, chua_tang = f1, 0
            tot_state = {k: v.detach().cpu().clone() for k, v in mh.state_dict().items()}
        else:
            chua_tang += 1
            if chua_tang >= KIEN_NHAN:
                break
    mh.load_state_dict(tot_state)
    return mh, tot, lich_su


def chay():
    sys.stdout.reconfigure(encoding="utf-8")
    may = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ghi("thiết bị:", may, torch.cuda.get_device_name(0) if may.type == "cuda" else "")
    train, val = du_lieu()
    if "BL_THU" in __import__("os").environ:          # chạy thử nhanh
        train, val = train.sample(5000, random_state=1), val.sample(1500, random_state=1)
    w2v = Word2Vec.load(str(FILE_W2V)).wv
    tu = list(w2v.index_to_key)
    tu_dien = {w: i + 2 for i, w in enumerate(tu)}
    nhung = np.zeros((len(tu) + 2, w2v.vector_size), dtype=np.float32)
    nhung[2:] = w2v.vectors
    nhung[1] = w2v.vectors.mean(axis=0)
    ytr = train["nhan"].map(CHI_SO).to_numpy()
    yva = val["nhan"].map(CHI_SO).to_numpy()
    RA.mkdir(parents=True, exist_ok=True)
    THU_MUC_MO_HINH.mkdir(parents=True, exist_ok=True)
    dong, lich_su_tat_ca, tot_chung = [], [], -1.0
    ma = {}
    for an, dropout, do_dai in itertools.product(*LUOI.values()):
        cfg = {"an": an, "dropout": dropout, "do_dai": do_dai}
        if do_dai not in ma:
            ma[do_dai] = (ma_hoa(train["dau_vao"], tu_dien, do_dai), ma_hoa(val["dau_vao"], tu_dien, do_dai))
        (Xtr, dotr), (Xva, dova) = ma[do_dai]
        ghi("cấu hình", cfg)
        t = time.perf_counter()
        mh, f1, ls = huan_luyen(cfg, nhung, Xtr, dotr, ytr, Xva, dova, yva, may)
        giay = time.perf_counter() - t
        f1_lop = f1_score(yva, du_doan(mh, Xva, dova, may), average=None, labels=range(len(NHAN)))
        dong.append({**cfg, "macro_f1_val": f1, **{f"f1_{n}_val": float(v) for n, v in zip(NHAN, f1_lop)},
                     "so_epoch": len(ls), "epoch_tot": int(np.argmax([x["macro_f1_val"] for x in ls])) + 1,
                     "giay": giay})
        lich_su_tat_ca += [{**cfg, **x} for x in ls]
        pd.DataFrame(dong).to_csv(RA / "bilstm_luoi.csv", index=False, encoding="utf-8")
        pd.DataFrame(lich_su_tat_ca).to_csv(RA / "bilstm_lich_su.csv", index=False, encoding="utf-8")
        if f1 > tot_chung:
            tot_chung = f1
            torch.save({"state": mh.state_dict(), "cau_hinh": cfg, "tu_dien": tu_dien, "nhan": list(NHAN),
                        "macro_f1_val": f1}, FILE_MH)
    ghi("tốt nhất:", pd.DataFrame(dong).sort_values("macro_f1_val").iloc[-1].to_dict())


if __name__ == "__main__":
    chay()
