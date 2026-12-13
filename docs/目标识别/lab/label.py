"""A synthetic label detector. Python 3.9+; add --rtl for optional Yosys checks."""
import argparse
import shutil
import subprocess
from pathlib import Path

WEIGHTS = (2, 2, -1, 2, 2, -1, -1, -1, -1)


def sample(level, left=3, top=2):
    """8x6 image with a bright 2x2 label, padded to 8x8."""
    rows = [[level if left <= x < left + 2 and top <= y < top + 2 else 0
             for x in range(8)] for y in range(6)]
    return [[0] * 8] + rows + [[0] * 8]


def window(image, x, y):
    return tuple(image[y + dy][x + dx] for dy in range(3) for dx in range(3))


def score(p):
    # Float reference uses a second expression to catch ordering/scale errors.
    core = (p[0] + p[1] + p[3] + p[4]) / 256
    edge = (p[2] + p[5] + p[6] + p[7] + p[8]) / 256
    reference = core - 0.5 * edge
    acc = sum(a * b for a, b in zip(p, WEIGHTS))
    assert -1275 <= acc <= 2040
    assert acc / 512 == reference
    return acc


def scan(image):
    windows, boxes = [], []
    for y in range(6):
        for x in range(6):
            p = window(image, x, y)
            windows.append(p)
            if score(p) >= 1280:
                # Undo the one-row padding. Clip to the original height.
                boxes.append((x, max(0, y - 1), x + 2, min(6, y + 1)))
    return windows, boxes


def check_rtl(windows):
    tool = shutil.which("yosys") or shutil.which("yowasp-yosys")
    if tool is None:
        raise SystemExit("Install Yosys or yowasp-yosys for --rtl.")
    checks = [(p, 1) for p in windows]
    for level in (159, 160, 255):
        checks.append((window(sample(level), 3, 3), 1))
    checks += [(tuple(255 if w < 0 else 0 for w in WEIGHTS), 1),
               ((0, 1, 2, 3, 4, 5, 6, 7, 8), 1),
               (window(sample(192), 3, 3), 0)]
    commands = ["read_verilog label.v", "prep -top label_stage"]
    for p, valid in checks:
        packed = int.from_bytes(bytes(p), "little")
        acc = score(p)
        # The SAT model observes registered outputs in the next time step.
        commands.append(
            f"sat -seq 2 -set-at 1 pixels 72'h{packed:018x} -set-at 1 valid_in {valid} "
            f"-prove-skip 1 -prove valid_out {valid} -prove score 12'h{acc & 4095:03x} "
            f"-prove hit {int(acc >= 1280)} -verify"
        )
    subprocess.run([tool, "-q", "-p", "; ".join(commands)],
                   cwd=Path(__file__).resolve().parent, check=True)
    print("RTL cases passed:", len(checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", action="store_true")
    args = parser.parse_args()
    windows, boxes = scan(sample(192))
    assert boxes == [(3, 2, 5, 4)]
    assert len(windows) == 36
    print("score map")
    for i in range(0, 36, 6):
        print(" ".join(f"{score(p):5d}" for p in windows[i:i+6]))
    print("boxes", boxes)
    for level, expected in [(0, []), (159, []), (160, boxes), (255, boxes)]:
        found = scan(sample(level))[1]
        assert found == expected
        print("level", level, "boxes", found)
    # No valid 3x3 window can start at column 6.
    assert scan(sample(192, left=6))[1] == []
    print("right-edge miss reproduced")
    if args.rtl:
        check_rtl(windows)


if __name__ == "__main__":
    main()
