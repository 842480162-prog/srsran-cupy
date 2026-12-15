from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

CHANNELS = dict(pbch=38, pdcch=60, pdsch=192, pusch=144, pucch=24)


def check(audit, result):
    stats = result["tests"]
    channels = defaultdict(Counter)
    device = "cpu" if result["backend"] == "numpy" else "gpu"
    ids = defaultdict(list)
    for key, row in audit.properties:
        if key == "dmrs":
            if row["backend"] != device:
                raise ValueError("Wrong DMRS backend")
            channel = channels[row["channel"]]
            channel["passed"] += 1
            for field in ("records", "pilots"):
                channel[field] += row[field]
            for field in row:
                if field.startswith("max_"):
                    channel[field] = max(channel[field], row[field])
            row = row["file"]
        ids[key].append(row)
    expected = list(product([0, 1, 0x1ACE1, 2**31-1], [0, 2, 3, 5, 7], [255, 512, 768]))
    if sorted(ids["gold"]) != sorted(expected):
        raise ValueError("Missing or duplicate Gold inputs")
    for kind, n in (("dmrs", 458), ("low_papr", 118)):
        files = [Path(p).name for p in result["vectors"]["files"]
                 if f"/{kind}/" in p and p.endswith(".dat")]
        if len(files) != n or sorted(ids[kind]) != sorted(files):
            raise ValueError(f"Incomplete {kind} vector execution")
    if {k: v["passed"] for k, v in channels.items()} != CHANNELS:
        raise ValueError("Incomplete DMRS channel coverage")
    stats.update(dmrs=channels, executed={k: sorted(v) for k, v in ids.items()},
                 by_file=Counter(Path(i.split("::")[0]).name for i in audit.selected),
                 max_abs_error=max(v["max_abs_error_header_gain"] for v in channels.values()),
                 coverage=dict(dmrs=CHANNELS, low_papr=118, gold=60))
