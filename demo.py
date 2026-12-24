"""Single-case demo.

    .venv\\Scripts\\python.exe demo.py "67YOF FELL DOWN STAIRS AT HOME, HIT HEAD. DX: CLOSED HEAD INJURY, HIP FX"
"""
import sys
import warnings

warnings.filterwarnings("ignore")

from src.config import CLASS_NAMES, CLASSES
from src.graph import run_case
from src.products import title_of
from src.schemas import label


def main():
    narr = " ".join(sys.argv[1:]) or "67YOF FELL DOWN STAIRS AT HOME, HIT HEAD. DX: CLOSED HEAD INJURY, HIP FRACTURE"
    st = run_case(narr)
    print("\nNARRATIVE (masked):", st["narrative_masked"])
    print("\nEXTRACTED FIELDS")
    for k, v in st["extracted"].items():
        lab = title_of(v) if k.startswith("Product") else label(k, v)
        print(f"  {k:17s} {v:>5}  {lab}")
    if st["validation_errors"]:
        print("  validator issues left:", st["validation_errors"])
    print(f"  validator retries: {st['retries']}")
    print("\nPREDICTION:", CLASS_NAMES[st["prediction"]])
    print("  " + "  ".join(f"{CLASS_NAMES[c]} {p:.0%}" for c, p in zip(CLASSES, st["meta_probs"])))
    print("\nEXPLANATION:", st["explanation"])
    print("  grounded:", st["grounded"], st["grounded_problems"] or "")
    print("\nROUTE:", "DOCTOR REVIEW" if st["route"] == "human" else "AUTO REPORT",
          ("- " + "; ".join(st["gate_reasons"])) if st["gate_reasons"] else "")
    print("\ntime per node (s):", st["timings"])


if __name__ == "__main__":
    main()
