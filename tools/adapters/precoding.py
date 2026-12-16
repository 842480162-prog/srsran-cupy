"""Group 8 uses its original vector tests and its own reference equalizer."""
import math
from pathlib import Path
import re


def check(audit, result):
    text = "\n".join(audit.stdout)
    transform = re.findall(r"Transform precoder official verification: 53/53 cases passed, "
                           r"max_data_err=([^,]+), max_noise_err=(\S+)", text)
    tpmi = re.findall(r"PUSCH TPMI official verification: 288/288 cases, "
                      r"576 rank checks passed, max_sinr_diff=(\S+) dB", text)
    if len(transform) != 1 or len(tpmi) != 1:
        raise ValueError("Incomplete transform or TPMI vector checks")
    errors = [float(e) for e in (*transform[0], tpmi[0])]
    if not all(math.isfinite(e) and e >= 0 for e in errors):
        raise ValueError("Invalid precoding metrics")
    header = Path("tests/vectors/precoding/srsran_25_10_headers/channel_equalizer_test_data.h")
    configs = re.findall(r'\{\{\d+,\s*(\d+),\s*\d+,\s*[-\d.eE]+,\s*[-\d.eE]+,\s*"(\w+)"\},',
                         header.read_text(encoding="utf-8"))
    zf = sum(kind == "ZF" and layers in ("1", "2") for layers, kind in configs)
    names = [i.split("::")[-1] for i in audit.selected]
    joint = sum(n.startswith("test_joint_2x2_offline_verification_asymmetric_channels[") for n in names)
    files = len(result["vectors"]["files"])
    if ((len(configs), zf, joint, files) != (126, 45, 12, 1001)
            or "test_group5_zf_equalizer_official_1xn_and_2xn_vectors" not in names
            or "test_pusch_demodulator_70_official_vectors_consistency" not in names):
        raise ValueError("Incomplete precoding reference checks")
    result["tests"].update(
        coverage=dict(files=files, transform=53, tpmi=288, ranks=576, demodulator=70,
                      reference_zf=zf, reference_2x2=joint),
        errors_by_metric=dict(data=errors[0], noise=errors[1], sinr_db=errors[2]),
    )
