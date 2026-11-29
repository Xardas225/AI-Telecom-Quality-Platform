"""Runner для eval graph (unbuffered output)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.eval_graph import run_eval

if __name__ == "__main__":
    start = __import__("time").time()
    results = run_eval()
    elapsed = __import__("time").time() - start

    passed = sum(1 for r in results if r and r.get("verdict") == "passed")
    partial = sum(1 for r in results if r and r.get("verdict") == "partial")
    failed = sum(1 for r in results if r and r.get("verdict") == "failed")

    print("\n" + "=" * 50)
    print(f"TOTAL: {passed} passed / {partial} partial / {failed} failed")
    print(f"Rate: {(passed+partial)*100//len(results)}% | Time: {elapsed:.0f}s")
    print(f"Eval cost: ~Y{len(results)*0.001:.3f}")

    print("\nERROR DIAGNOSES:")
    for r in results:
        if r and r.get("verdict") == "failed" and r.get("debug_analysis"):
            da = r["debug_analysis"]
            print(f"  {r['test_case']['id']}: [{da['error_type']}] {da['root_cause'][:70]}")
