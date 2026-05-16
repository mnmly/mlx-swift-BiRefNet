"""
Compare the raw 1024x1024 sigmoid masks produced by the Python reference and
the Swift / MLX port.
"""
import sys
import numpy as np


def main(py_path: str, sw_path: str) -> None:
    py = np.load(py_path).astype(np.float32)
    sw = np.fromfile(sw_path, dtype=np.float32).reshape(py.shape)

    abs_diff = np.abs(py - sw)
    sq_diff  = (py - sw) ** 2

    print(f"Python: mean={py.mean():.4f}  min={py.min():.4f}  max={py.max():.4f}")
    print(f"Swift : mean={sw.mean():.4f}  min={sw.min():.4f}  max={sw.max():.4f}")
    print()
    print(f"abs diff:  mean={abs_diff.mean():.6f}  max={abs_diff.max():.6f}")
    print(f"RMSE    :  {np.sqrt(sq_diff.mean()):.6f}")

    # Bin-by-bin agreement at common thresholds.
    for t in (0.5, 0.7, 0.9):
        py_bin = (py > t).astype(np.uint8)
        sw_bin = (sw > t).astype(np.uint8)
        iou = (py_bin & sw_bin).sum() / max(1, (py_bin | sw_bin).sum())
        agree = (py_bin == sw_bin).mean()
        print(f"thr={t}: pixel agreement={agree*100:.2f}%  IoU={iou:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
