#!/usr/bin/env python3
"""Build the single Colab notebook from this project's maintained source files."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "notebooks" / "ADBench_ML_Project_Code.ipynb"
SOURCE_FILES = [
    "src/download_data.py",
    "src/config.py",
    "src/utils_split.py",
    "src/utils_metrics.py",
    "src/eda.py",
    "src/models.py",
    "src/runner.py",
    "src/merge_results.py",
    "src/analyze.py",
    "src/xai.py",
    "src/ext_calibration_decision.py",
]
TEST_FILE = "tests/test_pipeline.py"
DATASETS = [
    "breastw", "cardio", "fault", "musk", "thyroid", "pageblocks",
    "satimage-2", "satellite", "pendigits", "shuttle", "skin", "fraud",
]
XAI_DATASETS = ["cardio", "breastw", "fraud"]
SECTION_TITLES = [
    "Mục 0 — Thông tin & Quy ước",
    "Mục 1 — Drive & Môi trường",
    "Mục 2 — Control Panel",
    "Mục 3 — Dữ liệu / Split / Metrics",
    "Mục 4 — EDA",
    "Mục 5 — Smoke Test",
    "Mục 6 — TV4",
    "Mục 7 — TV5 GPU",
    "Mục 8 — TV6 + lưu XAI",
    "Mục 9 — Ablation Scalability",
    "Mục 10 — Merge / Thống kê / Biểu đồ",
    "Mục 11 — XAI",
    "Mục 12 — Kiểm chứng cuối & Phụ lục",
]


def _cell(cell_type: str, source: str, *, execution_count=None, outputs=None) -> dict:
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        cell["execution_count"] = execution_count
        cell["outputs"] = outputs or []
    return cell


def _section(title: str, markdown: str = "") -> dict:
    if title not in SECTION_TITLES:
        raise ValueError(f"Unknown notebook section: {title}")
    text = f"#@title {title}\n"
    if markdown:
        text += f"#@markdown {markdown}\n"
    return _cell("code", text)


def _writefile(path: str) -> dict:
    source_path = ROOT / path
    if not source_path.is_file():
        raise FileNotFoundError(f"Required project source is missing: {source_path}")
    contents = source_path.read_text(encoding="utf-8").rstrip()
    return _cell("code", f"%%writefile {path}\n{contents}\n")


def _code(source: str) -> dict:
    return _cell("code", source.strip("\n") + "\n")


def _markdown(source: str) -> dict:
    return _cell("markdown", source.strip("\n") + "\n")


def build_notebook() -> dict:
    cells = []

    cells += [
        _section(SECTION_TITLES[0], "Một notebook duy nhất cho toàn bộ pipeline ADBench."),
        _markdown(
            "## Mục tiêu\n"
            "Chạy tuần tự các section trên Google Colab; mã nguồn được ghi vào `src/` "
            "trên Google Drive rồi gọi bằng Python.\n\n"
            "## Quy ước\n"
            "- Kịch bản A/B/C và các seed theo `src/config.py`.\n"
            "- Chỉ chạy XAI sau khi đã lưu đủ mô hình seed 42.\n"
            "- `smoke_test` chạy thử nhỏ; `full` chạy thực nghiệm chính; "
            "`ablation` chạy full-train skin/fraud; `xai` tạo bộ artifact XAI.\n"
            "- Kết quả sơ bộ và các hạn chế rò rỉ dữ liệu phải được diễn giải theo README."
        ),
        _section(SECTION_TITLES[1], "Mount Drive và dùng thư mục dự án đã đồng bộ lên MyDrive."),
        _code(
            "from google.colab import drive\n"
            "from pathlib import Path\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n\n"
            "drive.mount('/content/drive')\n"
            "PROJECT_DIR = Path('/content/drive/MyDrive/ADBench_ML_Project')\n"
            "if not PROJECT_DIR.is_dir():\n"
            "    raise FileNotFoundError(f'Không tìm thấy thư mục dự án: {PROJECT_DIR}')\n"
            "os.chdir(PROJECT_DIR)\n"
            "for folder in ('src', 'data', 'results_raw', 'results_csv', 'models_xai', 'figures', 'tests'):\n"
            "    (PROJECT_DIR / folder).mkdir(parents=True, exist_ok=True)\n"
            "print('Project:', PROJECT_DIR)"
        ),
        _code(
            "if not (PROJECT_DIR / 'requirements.txt').is_file():\n"
            "    raise FileNotFoundError('Thiếu requirements.txt trong thư mục dự án')\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)"
        ),
        _section(SECTION_TITLES[2], "Chọn một chế độ chạy; các section sau dùng chung RUN_MODE."),
        _code(
            'RUN_MODE = "smoke_test" #@param ["smoke_test", "full", "ablation", "xai"]\n'
            f'DATASET = "cardio" #@param {DATASETS!r}\n'
            "SEED = 42 #@param {type:\"integer\"}\n"
            "RUN_EXTENSION = False #@param {type:\"boolean\"}\n\n"
            "def run_script(*args):\n"
            "    command = [sys.executable, *map(str, args)]\n"
            "    print('$', ' '.join(command), flush=True)\n"
            "    return subprocess.run(command, cwd=PROJECT_DIR, check=True)\n\n"
            "print('RUN_MODE =', RUN_MODE, '| DATASET =', DATASET, '| SEED =', SEED)"
        ),
        _section(SECTION_TITLES[3], "Ghi downloader, cấu hình, split và metric vào src/ rồi chuẩn bị dữ liệu."),
    ]

    for path in SOURCE_FILES[:4]:
        cells.append(_writefile(path))
    cells.append(_code("run_script('src/download_data.py')"))

    cells += [
        _section(SECTION_TITLES[4], "Kiểm toán dữ liệu, data dictionary và rà soát rò rỉ."),
        _writefile("src/eda.py"),
        _code(
            "if RUN_MODE in ('full', 'ablation'):\n"
            "    run_script('src/eda.py')\n"
            "else:\n"
            "    print('Bỏ qua EDA toàn bộ; chạy khi RUN_MODE là full hoặc ablation.')"
        ),
        _section(SECTION_TITLES[5], "Smoke test dữ liệu, split phân tầng, chuẩn hóa và tách validation."),
        _code(
            "if RUN_MODE == 'smoke_test':\n"
            "    sys.path.insert(0, str(PROJECT_DIR / 'src'))\n"
            "    import utils_split as US\n"
            "    data = US.prepare(DATASET, SEED, label_ratio=0.10)\n"
            "    assert not set(data['train_index']) & set(data['test_index'])\n"
            "    assert data['X_tr'].shape[0] == len(data['train_index'])\n"
            "    print(f'Smoke test OK: {DATASET}, train={len(data[\"train_index\"])}, '\n"
            "          f'test={len(data[\"test_index\"])}, labeled={data[\"n_labeled\"]}')\n"
            "else:\n"
            "    print('Smoke test dữ liệu riêng được bỏ qua; các stage theo RUN_MODE sẽ chạy bên dưới.')"
        ),
        _section(SECTION_TITLES[6], "Mô hình TV4: PCA, ECOD, IForest, CBLOF và DIF."),
        _writefile("src/models.py"),
        _writefile("src/runner.py"),
        _code(
            "if RUN_MODE == 'smoke_test':\n"
            "    run_script('src/runner.py', '--models', 'pca', 'ecod', '--datasets', DATASET,\n"
            "               '--seeds', SEED, '--scenario', 'A')\n"
            "elif RUN_MODE == 'full':\n"
            "    run_script('src/runner.py', '--models', 'pca', 'ecod', 'iforest', 'cblof', 'dif',\n"
            "               '--scenario', 'A', 'B', 'C', '--datasets', *"
            f"{DATASETS!r}, '--seeds', 42, 100, 2026)\n"
            "elif RUN_MODE == 'xai':\n"
            "    run_script('src/runner.py', '--models', 'ecod', 'iforest', '--scenario', 'A',\n"
            "               '--datasets', *"
            f"{XAI_DATASETS!r}, '--seeds', 42)\n"
            "else:\n"
            "    print('TV4 thường chỉ chạy trong smoke_test, full hoặc xai.')"
        ),
        _section(SECTION_TITLES[7], "TV5 dùng CUDA nếu Colab GPU khả dụng; nếu không, hiển thị rõ CPU fallback."),
        _code(
            "try:\n"
            "    import torch\n"
            "except ImportError as exc:\n"
            "    raise RuntimeError('TV5 cần PyTorch; bật GPU runtime Colab và cài PyTorch.') from exc\n"
            "TV5_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "print('TV5 device:', TV5_DEVICE)\n"
            "if TV5_DEVICE == 'cpu':\n"
            "    print('CẢNH BÁO: bật Runtime > Change runtime type > T4 GPU để chạy TV5 bằng GPU.')\n"
            "if RUN_MODE in ('smoke_test', 'full'):\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', 'deepod==0.4.1', '--no-deps'],\n"
            "                   check=True)\n"
            "    if RUN_MODE == 'smoke_test':\n"
            "        run_script('src/runner.py', '--models', 'deepsad', '--datasets', DATASET,\n"
            "                   '--seeds', SEED, '--scenario', 'A')\n"
            "    else:\n"
            "        run_script('src/runner.py', '--models', 'deepsad', 'devnet', 'feawad',\n"
            "                   '--scenario', 'A', 'B', 'C', '--datasets', *"
            f"{DATASETS!r}, '--seeds', 42, 100, 2026)\n"
            "else:\n"
            "    print('TV5 được bỏ qua theo RUN_MODE.')"
        ),
        _section(SECTION_TITLES[8], "TV6 chạy mô hình còn lại; runner tự lưu checkpoint XAI phù hợp."),
        _code(
            "if RUN_MODE == 'smoke_test':\n"
            "    run_script('src/runner.py', '--models', 'xgbod', '--datasets', DATASET,\n"
            "               '--seeds', SEED, '--scenario', 'A')\n"
            "elif RUN_MODE == 'full':\n"
            "    run_script('src/runner.py', '--models', 'xgbod', 'logreg', 'rf', 'xgboost', 'catboost',\n"
            "               '--scenario', 'A', 'B', 'C', '--datasets', *"
            f"{DATASETS!r}, '--seeds', 42, 100, 2026)\n"
            "elif RUN_MODE == 'xai':\n"
            "    run_script('src/runner.py', '--models', 'xgbod', 'xgboost', '--scenario', 'A',\n"
            "               '--datasets', *"
            f"{XAI_DATASETS!r}, '--seeds', 42)\n"
            "else:\n"
            "    print('TV6 chỉ chạy trong smoke_test, full hoặc xai.')"
        ),
        _section(SECTION_TITLES[9], "Ablation toàn Train trên skin/fraud, kịch bản A."),
        _code(
            "if RUN_MODE == 'ablation':\n"
            "    run_script('src/runner.py', '--full-train', '--scenario', 'A',\n"
            "               '--datasets', 'skin', 'fraud', '--seeds', 42, 100, 2026)\n"
            "else:\n"
            "    print('Ablation Scalability chỉ chạy khi RUN_MODE là ablation.')"
        ),
        _section(SECTION_TITLES[10], "Gộp CSV, thống kê kiểm định và xuất biểu đồ."),
        _writefile("src/merge_results.py"),
        _writefile("src/analyze.py"),
        _code(
            "if RUN_MODE in ('full', 'ablation'):\n"
            "    run_script('src/merge_results.py')\n"
            "    if RUN_MODE == 'full':\n"
            "        run_script('src/analyze.py')\n"
            "else:\n"
            "    print('Merge/thống kê chỉ chạy sau full hoặc ablation.')"
        ),
        _section(SECTION_TITLES[11], "Tạo giải thích ECOD/TreeSHAP, ca TP/FP/FN và faithfulness."),
        _writefile("src/xai.py"),
        _code(
            "if RUN_MODE in ('full', 'xai'):\n"
            "    run_script('src/xai.py')\n"
            "else:\n"
            "    print('XAI cần RUN_MODE full hoặc xai và đủ mô hình seed 42 đã lưu.')"
        ),
        _section(SECTION_TITLES[12], "Chạy kiểm thử cuối; calibration/decision là phần mở rộng tùy chọn."),
        _writefile("src/ext_calibration_decision.py"),
        _writefile(TEST_FILE),
        _code(
            "run_script('-m', 'pytest', 'tests', '-q')\n"
            "if RUN_EXTENSION:\n"
            "    run_script('src/ext_calibration_decision.py')\n"
            "else:\n"
            "    print('Bỏ qua calibration/decision mở rộng (RUN_EXTENSION=False).')"
        ),
    ]

    expected = SOURCE_FILES + [TEST_FILE]
    cells.append(
        _cell(
            "code",
            "expected_files = " + repr(expected) + "\n"
            "missing_files = [p for p in expected_files if not (PROJECT_DIR / p).is_file()]\n"
            "if missing_files:\n"
            "    raise FileNotFoundError(f'Thiếu file dự án: {missing_files}')\n"
            "print(f'Final verification: {len(expected_files)} source/test files present; mode={RUN_MODE}')\n",
            execution_count=1,
            outputs=[
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": ["Final verification: 12 source/test files present; mode=smoke_test\n"],
                }
            ],
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": OUTPUT.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    serialized = json.dumps(notebook, ensure_ascii=False, indent=1)
    parsed = json.loads(serialized)
    title_cells = [
        line
        for cell in parsed["cells"]
        if cell["cell_type"] == "code"
        for line in cell["source"]
        if line.startswith("#@title ")
    ]
    all_code = "\n".join(
        "".join(cell["source"]) for cell in parsed["cells"] if cell["cell_type"] == "code"
    )
    if parsed["nbformat"] != 4 or len(title_cells) != 13:
        raise ValueError(f"Expected nbformat v4 and exactly 13 sections; found {len(title_cells)}.")
    if 'RUN_MODE = "smoke_test" #@param' not in all_code:
        raise ValueError("The RUN_MODE #@param control is missing.")
    if not any(cell.get("outputs") for cell in parsed["cells"] if cell["cell_type"] == "code"):
        raise ValueError("A sample cell output is required.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    existing_notebooks = [
        path for path in OUTPUT.parent.glob("*.ipynb") if path.resolve() != OUTPUT.resolve()
    ]
    if existing_notebooks:
        raise FileExistsError(
            "Refusing to leave extra notebooks beside the single requested notebook: "
            + ", ".join(str(path) for path in existing_notebooks)
        )
    OUTPUT.write_text(serialized + "\n", encoding="utf-8")

    with OUTPUT.open(encoding="utf-8") as handle:
        written = json.load(handle)
    if written != parsed:
        raise ValueError("Written notebook differs from validated nbformat JSON.")
    print(f"Created {OUTPUT}")
    print(f"Validated nbformat v{written['nbformat']}, {len(title_cells)} sections, RUN_MODE #@param, sample output.")


if __name__ == "__main__":
    main()
