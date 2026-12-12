import csv

with open("ball_positions.csv", encoding="utf-8") as f:
    seen = [int(r["frame"]) for r in csv.DictReader(f) if r["status"] == "DETECTED"]

gaps = [(b - a - 1, a + 1, b - 1) for a, b in zip(seen, seen[1:]) if b - a > 15]

for length, start, end in sorted(gaps, reverse=True)[:8]:
    print(f"frames {start}-{end}: {length} frames without detection")