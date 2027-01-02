"""一鍵打包 LabTube HW03 繳交用 ZIP（自動排除權重檔與暫存檔，確保 < 30 MB）。

執行：python package_submission.py
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 30 * 1024 * 1024  # LabTube 上限 30 MB (31,457,280 bytes)

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "weights",              # 老師規定無須附上模型權重檔（45 MB，包進去會超限）
    "runs",
    "dataset",
    "dataset_robust",
    "dataset_test_variants",
}
EXCLUDED_SUFFIXES = {".pt", ".pth", ".onnx", ".pyc", ".pyo", ".zip"}


def should_include(rel_path: Path) -> bool:
    """判斷檔案是否應納入 LabTube 繳交用 ZIP。"""
    if any(part in EXCLUDED_DIRS for part in rel_path.parts):
        return False
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return True


def build_submission_zip(output_path: Path | None = None, root: Path = ROOT) -> tuple[Path, int, int]:
    """打包專案程式碼與報告為未加密 ZIP，回傳 (zip路徑, 檔案數, 壓縮後位元組數)。"""
    out = output_path or (root / "HW03_submission.zip")
    out = Path(out).resolve()

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.resolve() != out and should_include(p.relative_to(root))
    )

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = (Path("HW03") / file_path.relative_to(root)).as_posix()
            zf.write(file_path, arcname=arcname)

    size_bytes = out.stat().st_size
    if size_bytes > MAX_BYTES:
        raise ValueError(
            f"打包結果為 {size_bytes / (1024 * 1024):.2f} MB，超過 LabTube 30 MB 上限！"
        )
    return out, len(files), size_bytes


def main():
    ap = argparse.ArgumentParser(description="打包 LabTube HW03 繳交用 ZIP（自動排除權重檔，確保 < 30 MB）")
    ap.add_argument("-o", "--output", default="HW03_submission.zip", help="輸出 ZIP 檔名")
    args = ap.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    zip_path, count, size_bytes = build_submission_zip(out_path)
    size_mb = size_bytes / (1024 * 1024)
    print(f"打包完成：{zip_path}")
    print(f"包含檔案：{count} 個｜壓縮大小：{size_mb:.2f} MB（上限 30.00 MB）")

    pdf_report = ROOT / "docs/HW03_期末專題報告.pdf"
    if not pdf_report.exists():
        print(
            "\n[提醒] 尚未在 docs/ 找到 HW03_期末專題報告.pdf！\n"
            "請先填好 docs/HW03_期末專題報告.html 中的組員學號姓名與影片連結，\n"
            "用 Chrome/Edge 列印另存成 docs/HW03_期末專題報告.pdf 後，再重跑一次本腳本。"
        )


if __name__ == "__main__":
    main()
