from functools import partial


def workloads(xp):
    import numpy as np

    from srsran_cupy.channel_coding import ldpc

    rng = np.random.default_rng(6122026)
    z = 128
    message = rng.integers(0, 2, size=22 * z, dtype=np.uint8)
    bits = xp.asarray(message)
    encoded = ldpc.encode(bits, ldpc.EncoderConfig(ldpc.BaseGraph.BG1, z)).bits
    metadata = ldpc.CodeBlockMetadata(
        base_graph=ldpc.BaseGraph.BG1,
        lifting_size=z,
        rv=1,
        modulation="QPSK",
        nref=4096,
        full_length=encoded.size,
        rm_length=3500,
    )
    matched = ldpc.rate_match(encoded, metadata).bits
    llrs = xp.where(encoded == 0, 10, -10).astype(xp.int8)
    decoder_config = ldpc.DecoderConfig(
        ldpc.BaseGraph.BG1,
        z,
        max_iterations=1,
        min_iterations=0,
        early_termination=False,
    )
    decoded = ldpc.decode(llrs, decoder_config).bits
    if not bool(xp.array_equal(decoded[: message.size], bits)):
        raise RuntimeError("LDPC benchmark roundtrip failed")

    encoder_config = ldpc.EncoderConfig(ldpc.BaseGraph.BG1, z)

    def encode_one(data):
        return ldpc.encode(data, encoder_config).bits

    def encode_batch(data, count):
        return xp.stack([encode_one(data) for _ in range(count)])

    def match_one(data):
        return ldpc.rate_match(data, metadata).bits

    def match_batch(data, count):
        return xp.stack([match_one(data) for _ in range(count)])

    def decode_one(data):
        return ldpc.decode(data, decoder_config).bits

    def decode_batch(data):
        results = ldpc.decode_batch(data, decoder_config)
        return xp.stack([item.bits for item in results])

    yield "encoder B=1", [z, 1], {
        "encode": (bits, partial(encode_one, bits))
    }
    yield "encoder B=8", [z, 8], {
        "encode_batch": (bits, partial(encode_batch, bits, 8))
    }
    yield "rate_match B=1", [z, 3500, 1], {
        "rate_match": (encoded, partial(match_one, encoded))
    }
    yield "rate_match B=8", [z, 3500, 8], {
        "rate_match_batch": (encoded, partial(match_batch, encoded, 8))
    }
    yield "decoder B=1", [z, 1], {"decode": (llrs, partial(decode_one, llrs))}
    yield "decoder B=8", [z, 8], {
        "decode_batch": (llrs, partial(decode_batch, xp.stack([llrs] * 8)))
    }
