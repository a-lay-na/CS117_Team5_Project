from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent.parent / "data/wuthering_waves"
total = Counter()
for split in ["train", "val", "test"]:
    c, files = Counter(), list((root / "labels" / split).glob("*.txt"))
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    total += c
    print(f"{split}: {len(files)} images, person={c[0]}, not_person={c[1]}, "
          f"person/img={c[0]/max(len(files),1):.2f}")
print("total:", dict(total))