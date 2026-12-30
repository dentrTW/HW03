"""核心影像處理與網頁推論邏輯的單元測試。

執行：python -m unittest discover -s tests -v
"""
import csv
import unittest
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import app
from image_ops import add_noise, blur, darken

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("*.jpg"))


class TestImageOps(unittest.TestCase):
    def setUp(self):
        self.img = np.full((120, 160, 3), 200, dtype=np.uint8)

    def test_darken_scales_and_clips(self):
        out = darken(self.img, 0.25)
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out == 50))

    def test_blur_preserves_shape_and_dtype(self):
        out = blur(self.img, 6)
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_add_noise_deterministic_with_seed(self):
        out1 = add_noise(self.img, 50, np.random.default_rng(42))
        out2 = add_noise(self.img, 50, np.random.default_rng(42))
        self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(out1.dtype, np.uint8)


class TestAppHelpers(unittest.TestCase):
    def test_to_bgr_supports_gray_rgb_rgba(self):
        gray = np.zeros((32, 32), dtype=np.uint8)
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        self.assertEqual(app.to_bgr(gray).shape, (32, 32, 3))
        self.assertEqual(app.to_bgr(rgb).shape, (32, 32, 3))
        self.assertEqual(app.to_bgr(rgba).shape, (32, 32, 3))

    def test_resize_sets_long_edge_to_640(self):
        wide = np.zeros((300, 600, 3), dtype=np.uint8)
        tall = np.zeros((800, 400, 3), dtype=np.uint8)
        self.assertEqual(max(app.resize(wide).shape[:2]), 640)
        self.assertEqual(max(app.resize(tall).shape[:2]), 640)

    def test_change_photo_default_intensity_matches_standard(self):
        img = np.full((64, 64, 3), 100, dtype=np.uint8)
        self.assertTrue(np.array_equal(app.change_photo(img, "原圖", 1.0), img))
        self.assertTrue(np.array_equal(app.change_photo(img, "變暗", 1.0), darken(img, 0.25)))
        self.assertTrue(np.array_equal(app.change_photo(img, "模糊", 1.0), blur(img, 6.0)))
        self.assertTrue(
            np.array_equal(app.change_photo(img, "雜訊", 1.0), add_noise(img, 50.0, np.random.default_rng(42)))
        )

    def test_draw_handles_edge_boxes(self):
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        boxes = [(1, "fresh_apple", 0.95, [170, 0, 199, 60]), (2, "rotten_banana", 0.72, [0, 150, 80, 199])]
        drawn = app.draw(canvas, boxes)
        self.assertEqual(drawn.shape, canvas.shape)
        self.assertEqual(drawn.dtype, np.uint8)
        self.assertGreater(drawn.sum(), 0)

    def test_freshness_advice_messages(self):
        self.assertIn("全數新鮮", app.freshness_advice(3, 3))
        self.assertIn("全數腐爛", app.freshness_advice(2, 0))
        self.assertIn("混合狀態", app.freshness_advice(3, 1))
        self.assertIn("未偵測到", app.freshness_advice(0, 0))


class TestEndToEndInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_rgb = cv2.cvtColor(cv2.imread(str(EXAMPLES[0])), cv2.COLOR_BGR2RGB)

    def test_single_detect(self):
        out_img, summary, table = app.detect(self.sample_rgb, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertIsNotNone(out_img)
        self.assertGreaterEqual(len(table), 1)
        self.assertIn("品管判定", summary)

    def test_compare_models(self):
        res = app.compare_models(self.sample_rgb, "雜訊", 0.45, 0.45, 1.0)
        self.assertEqual(len(res), 7)
        self.assertIsNotNone(res[0])
        self.assertIsNotNone(res[3])
        self.assertIn("比較條件", res[6])

    def test_stress_test_all_conditions(self):
        r_gal, b_gal, rows, status = app.stress_test_all_conditions(self.sample_rgb, 0.45, 0.45, 1.0)
        self.assertEqual(len(r_gal), 4)
        self.assertEqual(len(b_gal), 4)
        self.assertEqual(len(rows), 4)
        self.assertIn("四條件壓力測試完成", status)

    def test_batch_detect_and_csv(self):
        summary, gallery, rows, csv_path = app.batch_detect(
            [str(p) for p in EXAMPLES], app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0
        )
        self.assertEqual(len(gallery), len(EXAMPLES))
        self.assertGreaterEqual(len(rows), len(EXAMPLES))
        self.assertIn("批次檢測完成", summary)
        csv_file = Path(csv_path)
        self.assertTrue(csv_file.exists())
        with csv_file.open(encoding="utf-8-sig") as f:
            parsed = list(csv.reader(f))
        self.assertEqual(parsed[0][0], "檔案名稱")
        self.assertEqual(len(parsed) - 1, len(rows))
        csv_file.unlink(missing_ok=True)

    def test_analytics_artifacts(self):
        rows = app.load_benchmark_rows()
        self.assertEqual(len(rows), 9)
        fig1 = app.build_training_curves_figure()
        fig2 = app.build_dataset_distribution_figure()
        self.assertIsNotNone(fig1)
        self.assertIsNotNone(fig2)
        plt.close(fig1)
        plt.close(fig2)


if __name__ == "__main__":
    unittest.main()
