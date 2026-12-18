"""Split the winter list into per-month chunks: chunk_NNNN.txt (frames) + chunk_NNNN.out (products/YYYY/MM)."""
import sys
from pathlib import Path
from collections import defaultdict
lst, chunk_dir, prod_root, size = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
chunk_dir.mkdir(parents=True, exist_ok=True)
by_month = defaultdict(list)
for line in Path(lst).read_text().split():
    parts = line.split("/")
    by_month[(parts[-3], parts[-2])].append(line)
k = 0
for (y, m), frames in sorted(by_month.items()):
    for i in range(0, len(frames), size):
        (chunk_dir / f"chunk_{k:04d}.txt").write_text("\n".join(frames[i:i + size]) + "\n")
        (chunk_dir / f"chunk_{k:04d}.out").write_text(f"{prod_root}/{y}/{m}\n")
        k += 1
print(k, "chunks", {f"{y}-{m}": len(v) for (y, m), v in sorted(by_month.items())})
