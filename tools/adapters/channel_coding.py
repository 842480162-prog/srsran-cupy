from collections import Counter
import hashlib
import json

EXPECTED = dict(cpp_polar_stages=18, cpp_uci_encoder_and_crc_failure=8, crc_all_polynomials=66,
                short_encoder=19, short_detector=19, uci_decoder=160,
                uci_encoder_decoder_roundtrips=24, polar_interleaver_gold_and_roundtrips=140,
                polar_rate_matching_modes_and_roundtrip=4)


def check(audit, result):
    inputs = [v for key, v in audit.properties if key == "input"]
    counts = Counter(item["method"].removeprefix("test_") for item in inputs)
    if counts != EXPECTED:
        raise ValueError(f"Incomplete channel coding loops: {counts}")
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    result["tests"].update(coverage=dict(methods=9, loops=counts, input_sha256=digest),
                           seeds=[25, 46, 47], inputs=inputs)
