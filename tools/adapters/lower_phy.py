import re


def parse_ofdm(text):
    cases = {"MOD": {}, "DEM": {}}
    for line in text.splitlines():
        match = re.fullmatch(r"(MOD|DEM) \[ *(\d+)\].* err=(\S+) tol=(\S+) (PASS|FAIL)", line)
        if match:
            kind, index, error, limit, status = match.groups()
            if int(index) in cases[kind]:
                raise ValueError(f"Duplicate OFDM vector: {kind} {index}")
            cases[kind][int(index)] = dict(error=error, tolerance=limit, status=status)
    if any(set(rows) != set(range(25)) for rows in cases.values()):
        raise ValueError("Incomplete OFDM vector output (expected 25 MOD and 25 DEM)")
    rows = [entry for group in cases.values() for entry in group.values()]
    return dict(unit="向量", passed=sum(r["status"] == "PASS" for r in rows), total=50,
                cases=cases, max_abs_error=max(float(r["error"]) for r in rows)
                if all(r["status"] == "PASS" for r in rows) else None)


def check(audit, result):
    stats = parse_ofdm("\n".join(audit.stdout))
    if stats["passed"] != 50:
        raise ValueError("OFDM vector failure")
    result["tests"].update(coverage=dict(mod=25, dem=25), cases=stats["cases"],
                           max_abs_error=stats["max_abs_error"])
