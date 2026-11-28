"""Run the paper's tracer using the authors' later checked QK factorization."""
import argparse
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys


def pinned(checkout, revision):
    actual = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if actual != revision or subprocess.run(["git", "-C", checkout, "diff", "--quiet", "HEAD"]).returncode:
        raise ValueError(f"Expected clean tracked files at {revision} in {checkout}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paper", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("trace_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    pinned(args.paper, "f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559")
    pinned(args.library, "385b1f0fa132348b2cb948065cccf2436a978214")
    sys.path.insert(0, str(args.paper.resolve() / "lib/accpp_tracer/src"))
    from accpp_tracer import circuit

    path = args.library / "src/accpp_tracer/decomposition.py"
    spec = importlib.util.spec_from_file_location("accpp_tracer.checked_decomposition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # All recursive tracing, thresholds and post-decomposition assertions still
    # come from the paper checkout. Replace only preparation of U, S, V^T.
    circuit.get_omega_decomposition = module.get_omega_decomposition
    entry = args.paper / "experiments/trace.py"
    sys.argv = [str(entry), *args.trace_args]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
