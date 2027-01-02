"""核心影像處理、資料標註工具與網頁推論邏輯的單元測試。

執行：python -m unittest discover -s tests -v
"""
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import app
import package_submission
import plot_results
import prepare_data
from image_ops import add_noise, blur, darken, imread_unicode, imwrite_unicode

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
        clipped = darken(self.img, 2.0)
        self.assertTrue(np.all(clipped == 255))

    def test_blur_preserves_shape_and_dtype(self):
        out = blur(self.img, 6)
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_add_noise_deterministic_with_seed(self):
        out1 = add_noise(self.img, 50, np.random.default_rng(42))
        out2 = add_noise(self.img, 50, np.random.default_rng(42))
        self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(out1.dtype, np.uint8)

    def test_unicode_image_read_write_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_path = Path(tmpdir) / "中文目錄" / "水果測試.png"
            ok = imwrite_unicode(cn_path, self.img)
            self.assertTrue(ok)
            self.assertTrue(cn_path.exists())
            loaded = imread_unicode(cn_path)
            self.assertIsNotNone(loaded)
            self.assertTrue(np.array_equal(loaded, self.img))


class TestAppHelpers(unittest.TestCase):
    def test_to_bgr_supports_gray_rgb_rgba_and_swaps_channels(self):
        gray = np.full((8, 8), 128, dtype=np.uint8)
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        rgb[:, :] = [10, 20, 30]  # R=10, G=20, B=30
        rgba = np.zeros((8, 8, 4), dtype=np.uint8)
        rgba[:, :] = [10, 20, 30, 255]

        gray_bgr = app.to_bgr(gray)
        rgb_bgr = app.to_bgr(rgb)
        rgba_bgr = app.to_bgr(rgba)

        self.assertEqual(gray_bgr.shape, (8, 8, 3))
        self.assertTrue(np.all(gray_bgr == 128))
        self.assertTrue(np.all(rgb_bgr[0, 0] == [30, 20, 10]))
        self.assertTrue(np.all(rgba_bgr[0, 0] == [30, 20, 10]))

    def test_resize_sets_long_edge_to_640_and_preserves_aspect_ratio(self):
        wide = np.zeros((300, 600, 3), dtype=np.uint8)
        tall = np.zeros((800, 400, 3), dtype=np.uint8)
        self.assertEqual(app.resize(wide).shape, (320, 640, 3))
        self.assertEqual(app.resize(tall).shape, (640, 320, 3))

    def test_change_photo_default_and_custom_intensities(self):
        img = np.full((64, 64, 3), 100, dtype=np.uint8)
        self.assertTrue(np.array_equal(app.change_photo(img, "原圖", 1.0), img))
        self.assertTrue(np.array_equal(app.change_photo(img, "變暗", 1.0), darken(img, 0.25)))
        self.assertTrue(np.array_equal(app.change_photo(img, "變暗", 0.5), darken(img, 0.625)))
        self.assertTrue(np.array_equal(app.change_photo(img, "變暗", 2.0), darken(img, 0.10)))
        self.assertTrue(np.array_equal(app.change_photo(img, "模糊", 1.0), blur(img, 6.0)))
        self.assertTrue(np.array_equal(app.change_photo(img, "模糊", 1.5), blur(img, 9.0)))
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

    def test_imread_unicode_chinese_filename_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_path = Path(tmpdir) / "測試_蘋果_新鮮.jpg"
            sample = np.full((48, 64, 3), (10, 120, 240), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", sample)
            self.assertTrue(ok)
            buf.tofile(str(cn_path))

            loaded = app.imread_unicode(cn_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (48, 64, 3))

            corrupt_path = Path(tmpdir) / "損毀檔案.jpg"
            corrupt_path.write_bytes(b"not-a-valid-image")
            self.assertIsNone(app.imread_unicode(corrupt_path))
            self.assertIsNone(app.imread_unicode(Path(tmpdir) / "不存在.jpg"))

    def test_none_and_empty_inputs_handled_gracefully(self):
        img, msg, table = app.detect(None, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertIsNone(img)
        self.assertEqual(table, [])
        self.assertIn("請先上傳", msg)

        cmp_res = app.compare_models(None, "雜訊", 0.45, 0.45, 1.0)
        self.assertEqual(len(cmp_res), 7)
        self.assertIsNone(cmp_res[0])
        self.assertIsNone(cmp_res[3])

        r_gal, b_gal, rows, status = app.stress_test_all_conditions(None, 0.45, 0.45, 1.0)
        self.assertEqual((r_gal, b_gal, rows), ([], [], []))
        self.assertIn("請先上傳", status)

        summary, gal, b_rows, csv_path = app.batch_detect([], app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertEqual((gal, b_rows, csv_path), ([], [], None))
        self.assertIn("請先上傳", summary)

    def test_dynamic_markdown_and_p1_loaders(self):
        md = app.build_model_diff_md()
        self.assertIn("加強版 YOLOv8s", md)
        self.assertIn("517", md)

        nms_md, nms_rows, _ = app.load_nms_grid_data()
        self.assertIsInstance(nms_md, str)
        self.assertIsInstance(nms_rows, list)

        fc_md, fc_gal, fc_rows = app.load_failure_cases("全部")
        self.assertIsInstance(fc_md, str)
        self.assertIsInstance(fc_gal, list)
        self.assertIsInstance(fc_rows, list)

    def test_preset_params_and_batch_chart(self):
        self.assertEqual(app.get_preset_params("balanced"), (0.45, 0.45))
        self.assertEqual(app.get_preset_params("high_recall"), (0.25, 0.70))
        best_conf, best_iou = app.get_preset_params("best_f1")
        self.assertTrue(0.05 <= best_conf <= 0.95)
        self.assertTrue(0.10 <= best_iou <= 0.90)

        self.assertIsNone(app.build_batch_chart([]))
        fig = app.build_batch_chart([
            ["a.jpg", "#1", "新鮮蘋果", "新鮮", "0.95", "10.0"],
            ["b.jpg", "#1", "腐爛香蕉", "腐爛", "0.88", "10.0"],
        ])
        self.assertIsNotNone(fig)
        plt.close(fig)


class TestDataAndEvalUtils(unittest.TestCase):
    def test_prepare_data_read_boxes_bbox_and_polygon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lbl = Path(tmpdir) / "sample.txt"
            lbl.write_text(
                "0 0.5 0.5 0.2 0.4\n\n"
                "3 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n",
                encoding="utf-8",
            )
            boxes = prepare_data.read_boxes(lbl)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(boxes[0][0], 0)
            self.assertAlmostEqual(boxes[0][1], 0.5)
            self.assertEqual(boxes[1][0], 3)
            self.assertAlmostEqual(boxes[1][1], 0.2)
            self.assertAlmostEqual(boxes[1][2], 0.4)
            self.assertAlmostEqual(boxes[1][3], 0.2)
            self.assertAlmostEqual(boxes[1][4], 0.4)

    def test_plot_results_iou(self):
        self.assertAlmostEqual(plot_results.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(plot_results.iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(plot_results.iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0)

    def test_plot_results_read_truth_nonsquare(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lbl = Path(tmpdir) / "rect.txt"
            lbl.write_text("1 0.5 0.5 0.5 0.25\n", encoding="utf-8")
            boxes = plot_results.read_truth(lbl, width=800, height=400)
            self.assertEqual(len(boxes), 1)
            cls_id, coords = boxes[0]
            self.assertEqual(cls_id, 1)
            self.assertEqual(coords, [200.0, 150.0, 600.0, 250.0])

    def test_plot_results_match_detections(self):
        truth = [(0, [0, 0, 100, 100]), (1, [200, 200, 300, 300]), (4, [400, 400, 500, 500])]
        pred = [
            (0, [2, 2, 98, 98], 0.95),      # TP
            (3, [205, 205, 295, 295], 0.8), # CLS error (pred 3, true 1)
            (1, [600, 600, 650, 650], 0.6), # FP
        ]
        tp, cls_err, fp_idx, fn_idx = plot_results.match_detections(pred, truth, iou_thresh=0.5)
        self.assertEqual(len(tp), 1)
        self.assertEqual(len(cls_err), 1)
        self.assertEqual(fp_idx, [2])
        self.assertEqual(fn_idx, [2])

    def test_package_submission_excludes_weights_and_under_30mb(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmpdir:
            out_zip = Path(tmpdir) / "test_submission.zip"
            zip_path, count, size_bytes = package_submission.build_submission_zip(out_zip)
            self.assertTrue(zip_path.exists())
            self.assertGreater(count, 10)
            self.assertLess(size_bytes, package_submission.MAX_BYTES)
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                self.assertTrue(any(n.endswith("app.py") for n in names))
                self.assertTrue(any("HW03_期末專題報告.html" in n for n in names))
                self.assertFalse(any(n.endswith(".pt") for n in names))
                self.assertFalse(any("/.git/" in n for n in names))


class TestEndToEndInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bgr = app.imread_unicode(EXAMPLES[0])
        assert bgr is not None
        cls.sample_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def test_single_detect(self):
        out_img, summary, table = app.detect(self.sample_rgb, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertIsNotNone(out_img)
        self.assertGreaterEqual(len(table), 1)
        self.assertIn("品管判定", summary)

        out_img2, _, _, payload = app.detect_with_json(self.sample_rgb, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertIsNotNone(out_img2)
        self.assertEqual(payload["condition"], "原圖")
        self.assertEqual(payload["counts"]["total"], len(payload["detections"]))

    def test_detect_video_and_empty_input(self):
        v_none, msg_none, fig_none = app.detect_video(None, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0)
        self.assertIsNone(v_none)
        self.assertIsNone(fig_none)
        self.assertIn("請先上傳影片", msg_none)

        out_video = None
        fig = None
        with tempfile.TemporaryDirectory() as tmpdir:
            src_video = Path(tmpdir) / "sample.mp4"
            frame_bgr = app.imread_unicode(EXAMPLES[0])
            assert frame_bgr is not None
            h, w = frame_bgr.shape[:2]
            writer = cv2.VideoWriter(str(src_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
            for _ in range(4):
                writer.write(frame_bgr)
            writer.release()

            try:
                out_video, summary, fig = app.detect_video(
                    str(src_video), app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0, frame_stride=2, max_frames=10
                )
                self.assertIsNotNone(out_video)
                self.assertTrue(Path(out_video).exists())
                self.assertIn("影片偵測完成", summary)
                self.assertIn("共處理 4 幀", summary)
                self.assertIsNotNone(fig)
            finally:
                if fig is not None:
                    plt.close(fig)
                if out_video is not None:
                    Path(out_video).unlink(missing_ok=True)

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

    def test_batch_detect_and_csv_including_chinese_filename(self):
        csv_file = None
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_copy = Path(tmpdir) / "測試_中文檔名.jpg"
            shutil.copy2(EXAMPLES[0], cn_copy)
            input_paths = [str(p) for p in EXAMPLES] + [str(cn_copy)]

            try:
                summary, gallery, rows, csv_path = app.batch_detect(
                    input_paths, app.ROBUST_KEY, "原圖", 0.45, 0.45, 1.0
                )
                self.assertEqual(len(gallery), len(input_paths))
                self.assertGreaterEqual(len(rows), len(input_paths))
                self.assertIn("批次檢測完成", summary)
                csv_file = Path(csv_path)
                self.assertTrue(csv_file.exists())
                with csv_file.open(encoding="utf-8-sig") as f:
                    parsed = list(csv.reader(f))
                self.assertEqual(parsed[0][0], "檔案名稱")
                self.assertEqual(len(parsed) - 1, len(rows))
                self.assertTrue(any(row[0] == "測試_中文檔名.jpg" for row in parsed[1:]))
            finally:
                if csv_file is not None:
                    csv_file.unlink(missing_ok=True)

    def test_analytics_artifacts(self):
        raw_results = json.loads((ROOT / "results/test_results.json").read_text(encoding="utf-8"))
        expected_rows = sum(len(conds) for conds in raw_results.values())
        rows = app.load_benchmark_rows()
        self.assertEqual(len(rows), expected_rows)
        self.assertGreaterEqual(len(rows), 9)

        fig1 = app.build_training_curves_figure()
        fig2 = app.build_dataset_distribution_figure()
        self.assertIsNotNone(fig1)
        self.assertIsNotNone(fig2)
        plt.close(fig1)
        plt.close(fig2)


if __name__ == "__main__":
    unittest.main()
