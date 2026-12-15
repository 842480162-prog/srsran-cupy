from collections import Counter
import hashlib
import json


EXPECTED = dict(
    encode_message=1020,
    segment_tx_transport=11,
    segment_rx_llrs=11,
    rate_match_full=25,
    rate_dematch_llrs=25,
    rate_match_rematch=25,
    decode_llrs=4400,
    decode_zero_llr=102,
    decode_minuscule_llr=102,
)


def check(audit, result):
    inputs = [value for key, value in audit.properties if key == "input"]
    counts = Counter(item["method"] for item in inputs)
    if counts != EXPECTED:
        raise ValueError(f"Incomplete LDPC loops: {dict(counts)}")
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    result["tests"].update(
        coverage=dict(vectors=276, loops=counts, input_sha256=digest),
        inputs=inputs,
    )
