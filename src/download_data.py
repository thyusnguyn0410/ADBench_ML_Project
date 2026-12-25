"""Tải 12 file .npz từ kho chính thức ADBench, đúng commit đã khóa."""
import urllib.request
import config as C

BASE = f"https://raw.githubusercontent.com/Minqi824/ADBench/{C.ADBENCH_COMMIT}/adbench/datasets/Classical/"

if __name__ == "__main__":
    C.DATA_DIR.mkdir(exist_ok=True)
    for stem in C.DATASETS.values():
        path = C.DATA_DIR / f"{stem}.npz"
        if not path.exists():
            print("Tải", path.name)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + path.name, tmp)
            tmp.replace(path)
    print("Đủ 12 bộ dữ liệu.")
