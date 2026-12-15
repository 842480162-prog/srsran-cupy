"""Parse srsRAN release_25_10's PUCCH configuration variants without evaluating C++."""

from pathlib import Path
import re


_CASE = re.compile(
    r'\{dmrs_pucch_estimator::format([234])_configuration\{\{\{(\d+), (\d+)\}, '
    r'cyclic_prefix::NORMAL, pucch_group_hopping::NEITHER, (\d+), (\d+), '
    r'(\d+), \{(\d*)\}, \{(\d+)\}\}, ([^{}]+)\}, '
    r'\{"test_data/(dmrs_pucch_estimator_test_output\d+\.dat)"\}\},'
)


def parse_pucch_header(header: Path) -> list[tuple[str, dict]]:
    """Read the 24 official cases with normal CP and no group/sequence hopping."""
    cases = []
    for line in header.read_text(encoding="utf-8").splitlines():
        if "dmrs_pucch_estimator_test_output" not in line:
            continue
        match = _CASE.fullmatch(line.strip())
        if not match:
            raise ValueError(f"Unknown PUCCH test configuration: {line}")
        fmt, mu, slot, start, length, rb, hop, port, options, filename = match.groups()
        if filename != f"dmrs_pucch_estimator_test_output{len(cases)}.dat":
            raise ValueError(f"Unexpected PUCCH file order: {filename}")
        if int(slot) >= 10 << int(mu):
            raise ValueError("PUCCH slot index is outside the radio frame")
        kwargs = dict(
            pucch_format=int(fmt), slot=int(slot), start_symbol=int(start),
            duration=int(length), start_rb=int(rb), second_hop_rb=int(hop) if hop else None,
            port=int(port),
        )
        if fmt == "2":
            count, identity = options.split(", ")
            kwargs.update(n_rbs=int(count), n_id=int(identity))
        else:
            if fmt == "3":
                identity, count, flag = options.split(", ")
                kwargs.update(n_rbs=int(count))
            else:
                identity, flag, occ = options.split(", ")
                kwargs.update(occ_index=int(occ))
            if flag not in ("true", "false"):
                raise ValueError("Invalid PUCCH additional DM-RS flag")
            kwargs.update(n_id=int(identity), additional_dmrs=flag == "true")
        cases.append((filename, kwargs))
    if len(cases) != 24:
        raise ValueError(f"Expected 24 PUCCH configurations, got {len(cases)}")
    return cases
