"""Kiểm thử Bước 3: đầu vào, TF-IDF và vector trung bình."""
import unittest

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec

from src.config import dau_vao
from src.features import VectorTrungBinh, tao_tfidf

CAU = [["good", "coffee", "not", "bad"], ["bad", "taste", "awful"], ["good", "tea"]] * 20


class DauVao(unittest.TestCase):
    def test_ghep_tieu_de_truoc(self):
        b = pd.DataFrame({"tieu_de": ["not bad", ""], "van_ban": ["it is ok", "great"]})
        self.assertEqual(dau_vao(b).tolist(), ["not bad it is ok", "great"])


class TfIdf(unittest.TestCase):
    def test_tach_theo_khoang_trang_giu_tu_ngan(self):
        vec = tao_tfidf((1, 3), 1000, min_df=1).fit(["not bad at all", "emo_smile so good"])
        tu = set(vec.get_feature_names_out())
        self.assertIn("not bad", tu)
        self.assertIn("not bad at", tu)
        self.assertIn("emo_smile", tu)
        self.assertIn("at", tu)                       # mặc định của sklearn bỏ từ 1 ký tự, ở đây giữ

    def test_chi_hoc_tu_tren_du_lieu_fit(self):
        vec = tao_tfidf((1, 1), 1000, min_df=1).fit(["good coffee"])
        self.assertEqual(vec.transform(["unknown words"]).nnz, 0)


class VectorTB(unittest.TestCase):
    def test_trung_binh_dung(self):
        w2v = Word2Vec(CAU, vector_size=8, min_count=1, seed=1, workers=1, epochs=2)
        X = VectorTrungBinh(w2v.wv).transform(["good coffee", "zzz", "good zzz"])
        np.testing.assert_allclose(X[0], (w2v.wv["good"] + w2v.wv["coffee"]) / 2, rtol=1e-6)
        np.testing.assert_array_equal(X[1], np.zeros(8))           # không từ nào trong từ điển
        np.testing.assert_allclose(X[2], w2v.wv["good"], rtol=1e-6)  # bỏ qua từ lạ
        self.assertEqual(X.dtype, np.float32)

    def test_fasttext_ghep_duoc_tu_la(self):
        ft = FastText(CAU, vector_size=8, min_count=1, seed=1, workers=1, epochs=2, bucket=1000)
        X = VectorTrungBinh(ft.wv).transform(["coffees"])
        self.assertTrue(np.abs(X[0]).sum() > 0)


if __name__ == "__main__":
    unittest.main()
