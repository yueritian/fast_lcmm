"""Environment checks and a small FastLCMM smoke test."""
from __future__ import annotations
import sys, time, importlib

def are_you_ok(run_smoke_test: bool = True) -> bool:
    """Run dependency, GPU, dataset, and optional smoke-test checks."""
    W   = 58
    ok_all = True

    def _pr(label, ok, detail=""):
        nonlocal ok_all
        c  = "\033[92m" if ok else "\033[91m"
        off= "\033[0m"
        print(f"  {c}{'OK' if ok else 'FAIL'}{off} {label:<30s} {detail}")
        if not ok:
            ok_all = False

    print("=" * W)
    print("  fastlcmm -- Environment Check")
    print("=" * W)

    # 1. Python
    pv = sys.version_info
    py_ok = pv.major == 3 and pv.minor >= 11
    _pr("Python version", py_ok,
        f"{pv.major}.{pv.minor}.{pv.micro}"
        + ("" if py_ok else "  (need >= 3.11)"))

    # 2. PyTorch
    torch = None
    try:
        import torch as _torch
        torch = _torch
        tv = torch.__version__
        torch_ok = int(tv.split(".")[0]) >= 2
        _pr("PyTorch", torch_ok,
            tv + ("" if torch_ok else "  (need >= 2.0)"))
    except ImportError:
        _pr("PyTorch", False, "NOT INSTALLED  pip install torch")

    # CUDA / GPU availability check
    if torch is not None:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem  = torch.cuda.get_device_properties(0).total_memory/1e9
            _pr("CUDA / GPU", True, f"{name}  ({mem:.1f} GB)")
            _pr("CUDA version", True, torch.version.cuda or "?")
        else:
            # CUDA / GPU availability check
            c   = "\033[93m"   # Internal implementation note
            off = "\033[0m"
            print(f"  {c}WARN{off} {'CUDA / GPU':<30s} "
                  f"Not available  (CPU mode, slower)")

    # Internal implementation note
    for pkg in ["numpy","pandas","scipy","sklearn","matplotlib"]:
        real = pkg
        try:
            m = importlib.import_module(real)
            _pr(f"  {pkg}", True, getattr(m,"__version__","?"))
        except ImportError:
            _pr(f"  {pkg}", False,
                f"NOT INSTALLED  pip install {pkg}")

    # Internal implementation note
    print()
    print("  Datasets:")
    try:
        from ._data import load_data_hlme
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = load_data_hlme(verbose=False)
        _pr("  data_hlme", True,
            f"{df['ID'].nunique()} subjects, {len(df)} obs")
    except Exception as e:
        _pr("  data_hlme", False, str(e)[:50])

    try:
        from ._data import load_paquid
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = load_paquid(verbose=False)
        _pr("  paquid", True,
            f"{df['ID'].nunique()} subjects, {len(df)} obs")
    except Exception as e:
        _pr("  paquid", False, str(e)[:50])

    # Internal implementation note
    if run_smoke_test and torch is not None:
        print()
        print("  Smoke test (K=1, n=50, 10 time points):")
        try:
            t0 = time.time()
            from ._data import load_data_hlme
            from ._fit  import hlme
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = load_data_hlme(verbose=False)
            subj50 = df["ID"].unique()[:50]
            df50   = df[df["ID"].isin(subj50)].copy()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = hlme(df50, fixed="Y ~ Time", random="~ 1",
                     subject="ID", ng=1, rep=1,
                     maxiter=100, device=dev, verbose=False)
            dt = time.time() - t0
            ll_ok = isinstance(m.loglik, float) and m.loglik < 0
            _pr("  K=1 fit", ll_ok,
                f"loglik={m.loglik:.2f}  ({dt:.1f}s)")
        except Exception as e:
            _pr("  K=1 fit", False, str(e)[:60])

    # Internal implementation note
    print()
    if ok_all:
        print("  \033[92m All checks passed - fastlcmm is ready!\033[0m")
    else:
        print("  \033[91m Some checks failed. See FAIL items above.\033[0m")
    print("=" * W)
    return ok_all
