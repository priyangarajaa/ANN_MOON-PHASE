"""
check_setup.py
--------------
Phase 1 verification script.
Run:  python check_setup.py
"""

import importlib
import sys

import config  # also creates models/ and outputs/ if missing

# (import name, pip package name)
REQUIRED_LIBRARIES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("tensorflow", "tensorflow"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("streamlit", "streamlit"),
]


def check_python_version():
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if not ((3, 10) <= (version.major, version.minor) <= (3, 12)):
        print("  [WARNING] Python 3.10-3.12 is recommended for TensorFlow.")
    print()


def check_libraries():
    print("Checking libraries:")
    all_ok = True
    for import_name, pip_name in REQUIRED_LIBRARIES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  [OK]      {pip_name:<14} {version}")
        except ImportError as error:
            all_ok = False
            print(f"  [MISSING] {pip_name:<14} -> run: pip install {pip_name}")
            print(f"            ({error})")
    print()
    return all_ok


def check_folders():
    print("Checking folders:")
    folders = [
        config.BASE_DIR / "src",
        config.MODELS_DIR,
        config.OUTPUTS_DIR,
        config.BASE_DIR / "notebooks",
        config.BASE_DIR / "tests",
    ]
    all_ok = True
    for folder in folders:
        status = "[OK]     " if folder.is_dir() else "[MISSING]"
        if not folder.is_dir():
            all_ok = False
        print(f"  {status} {folder.name}/")

    init_file = config.BASE_DIR / "src" / "__init__.py"
    if init_file.exists():
        print("  [OK]      src/__init__.py")
    else:
        all_ok = False
        print("  [MISSING] src/__init__.py  -> create an empty file with this name")
    print()
    return all_ok


def check_tensorflow():
    print("Running a quick TensorFlow test:")
    try:
        import tensorflow as tf

        result = tf.reduce_sum(tf.constant([[1.0, 2.0], [3.0, 4.0]])).numpy()
        devices = [d.device_type for d in tf.config.list_physical_devices()]
        print(f"  [OK]      1+2+3+4 = {result}  (devices: {', '.join(devices)})")
        print()
        return True
    except Exception as error:  # broad on purpose: we want to report any failure
        print(f"  [FAILED]  {error}")
        print()
        return False


if __name__ == "__main__":
    print("=" * 55)
    print(" ANN Make Moons - Phase 1 Setup Check")
    print("=" * 55)
    check_python_version()
    libs_ok = check_libraries()
    folders_ok = check_folders()
    tf_ok = check_tensorflow() if libs_ok else False

    if libs_ok and folders_ok and tf_ok:
        print("SUCCESS: Your environment is ready for Phase 2!")
    else:
        print("Some checks failed. Fix the items marked above and run again.")
