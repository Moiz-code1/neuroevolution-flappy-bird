"""Quick check that the environment works.   python src/check_setup.py"""
import importlib
import sys

print(f"Python {sys.version.split()[0]}  ({sys.executable})")
ok = True
for mod in ["numpy", "pandas", "scipy", "matplotlib", "PIL", "imageio", "reportlab", "pygame"]:
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  MISSING  {mod}  ({e})")

if ok:
    from ga import GAConfig, run
    log, best, _ = run(GAConfig(budget=200), seed=0)
    print(f"  OK   GA test run: 4 generations, best fitness {log[-1]['best_so_far']:.1f}")
    print("\nAll good! Everything is set up.")
else:
    print("\nSomething is missing. Run setup_windows.bat again.")
    sys.exit(1)
