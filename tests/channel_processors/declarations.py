"""解析 srsRAN 处理器声明。生产链路不导入测试数据。"""

import re


def require(value, message):
    if not value:
        raise ValueError(message)


DECL = re.compile(
    r"\s*\{\{(?P<grid>\d+), 14, \{std::nullopt, \{(?P<mu>\d+), (?P<slot>\d+)\}, "
    r"(?P<rnti>\d+), (?P<bwp_size>\d+), (?P<bwp_start>\d+), cyclic_prefix::NORMAL, "
    r"\{\{modulation_scheme::(?P<mod>QPSK|QAM16|QAM64|QAM256), (?P<rv>\d+)\}\}, "
    r"(?P<nid>\d+), pdsch_processor::pdu_t::(?P<ref>PRB0|CRB0), \{(?P<dmrs>[^}]+)\}, "
    r"dmrs_type::TYPE1, (?P<dmrs_id>\d+), (?P<scid>\d+), (?P<cdm>\d+), "
    r"rb_allocation::make_type1\((?P<rb_start>\d+), (?P<rb_count>\d+)\), "
    r"(?P<start>\d+), (?P<nsyms>\d+), ldpc_base_graph_type::BG(?P<bg>[12]), "
    r"units::bytes\((?P<lbrm>\d+)\), \{(?P<reserved>.*)\}, std::nullopt, 0, 0, "
    r"precoding_configuration::make_wideband\(make_identity\((?P<layers>[1-4])\)\)\}\}, "
    r'\{"test_data/(?P<tb>[^"/]+)"\}, \{"test_data/(?P<output>[^"/]+)"\}\},'
)
PATTERN = re.compile(r"\{(\d+), (\d+), (\d+), \{([^}]+)\}, \{([^}]+)\}\}")


def mask(text, length):
    v = [int(x.strip()) for x in text.split(",")]
    require(len(v) == length and set(v) <= {0, 1}, "invalid vendor bit mask")
    return [i for i, x in enumerate(v) if x]


def parse_dl(line, tb_bytes):
    match = DECL.fullmatch(line)
    require(match is not None, "unsupported vendor declaration")
    d = match.groupdict()
    matches = list(PATTERN.finditer(d["reserved"]))
    require(", ".join(m[0] for m in matches) == d["reserved"], "unparsed reserved fields")
    reserved = [
        dict(
            rb_begin=int(m[1]),
            rb_end=int(m[2]),
            rb_stride=int(m[3]),
            re_offsets=mask(m[4], 12),
            symbols=mask(m[5], 14),
        )
        for m in matches
    ]
    cfg = dict(
        direction="pdsch",
        grid_n_rb=int(d["grid"]),
        numerology=int(d["mu"]),
        slot_index=int(d["slot"]),
        cp="normal",
        rnti=int(d["rnti"]),
        n_id=int(d["nid"]),
        bwp_start_rb=int(d["bwp_start"]),
        bwp_size_rb=int(d["bwp_size"]),
        rb_start=int(d["rb_start"]),
        rb_count=int(d["rb_count"]),
        start_symbol=int(d["start"]),
        nof_symbols=int(d["nsyms"]),
        modulation={"QPSK": "QPSK", "QAM16": "16QAM", "QAM64": "64QAM", "QAM256": "256QAM"}[
            d["mod"]
        ],
        nof_layers=int(d["layers"]),
        base_graph=int(d["bg"]),
        rv=int(d["rv"]),
        tbs_bits=tb_bytes * 8,
        tbs_lbrm_bytes=int(d["lbrm"]),
        dmrs_type=1,
        dmrs_scrambling_id=int(d["dmrs_id"]),
        n_scid=int(d["scid"]),
        dmrs_symbols=mask(d["dmrs"], 14),
        cdm_groups_without_data=int(d["cdm"]),
        reserved=reserved,
        dmrs_reference=d["ref"],
        rx_ports=[],
        dc_position=None,
        transform_precoding=False,
        uci_harq_bits=0,
        uci_csi1_bits=0,
        uci_csi2_bits=0,
        new_data=True,
    )
    # One uniform vector contract, including L=1. No case-specific power fitting.
    # make_identity in the tagged C++ library is I/sqrt(L), while the archived
    # MATLAB-generated processor vectors use I. Retain this difference explicitly.
    layers = cfg["nof_layers"]
    cfg["precoding_weights"] = [
        [[float(p == l), 0.0] for l in range(layers)] for p in range(layers)
    ]
    cfg["precoding_convention"] = "explicit per-port unit identity for archived official vectors"
    return cfg, d


def parse_ul(s, tbs):
    m = re.fullmatch(
        r"\{\{(\d+), 14, \{std::nullopt, \{(\d+), (\d+)\}, (\d+), (\d+), (\d+), cyclic_prefix::NORMAL, "
        r"\{modulation_scheme::(\w+), ([.\d]+)\}, \{\{(\d+), ldpc_base_graph_type::BG(\d), true\}\}, "
        r"\{(\d+), (\d+), csi_part2_size\((\d+)\), ([.\d]+), ([.\d]+), ([.\d]+), ([.\d]+)\}, "
        r"(\d+), 1, \{([0-9, ]+)\}, \{([0-9, ]+)\}, pusch_processor::dmrs_(transform_precoding_)?configuration\(\{([^}]+)\}\), "
        r"rb_allocation::make_type1\((\d+), (\d+)\), (\d+), (\d+), units::bytes\((\d+)\), (\d+)\}\}",
        s.split('}}, {"test_data/')[0] + "}}",
    )
    if not m:
        raise ValueError(s)
    (
        grid,
        mu,
        slot,
        rnti,
        bsize,
        bstart,
        mod,
        rate,
        rv,
        bg,
        ack,
        c1,
        c2,
        alpha,
        bh,
        b1,
        b2,
        nid,
        ports,
        mask,
        trans,
        dmrs,
        start,
        nrb,
        l0,
        nl,
        lbrm,
        dc,
    ) = m.groups()
    if trans:
        sid, scid, cdm = int(dmrs), 0, 2
    else:
        t, sid, scid, cdm = dmrs.split(", ")
        if t != "dmrs_type::TYPE1":
            raise ValueError(t)
    return dict(
        direction="pusch",
        grid_n_rb=int(grid),
        numerology=int(mu),
        slot_index=int(slot),
        cp="normal",
        rnti=int(rnti),
        n_id=int(nid),
        bwp_start_rb=int(bstart),
        bwp_size_rb=int(bsize),
        rb_start=int(start),
        rb_count=int(nrb),
        start_symbol=int(l0),
        nof_symbols=int(nl),
        modulation={"QPSK": "QPSK", "QAM16": "16QAM", "QAM64": "64QAM", "QAM256": "256QAM"}[mod],
        nof_layers=1,
        base_graph=int(bg),
        rv=int(rv),
        tbs_bits=tbs,
        tbs_lbrm_bytes=int(lbrm),
        dmrs_type=1,
        dmrs_scrambling_id=int(sid),
        n_scid=int(scid),
        dmrs_symbols=[i for i, v in enumerate(mask.split(", ")) if v == "1"],
        cdm_groups_without_data=int(cdm),
        reserved=[],
        dmrs_reference="CRB0",
        rx_ports=list(map(int, ports.split(", "))),
        dc_position=int(dc),
        transform_precoding=bool(trans),
        uci_harq_bits=int(ack),
        uci_csi1_bits=int(c1),
        uci_csi2_bits=int(c2),
        new_data=True,
        target_code_rate=float(rate),
        alpha=float(alpha),
        beta_harq=float(bh),
        beta_csi1=float(b1),
        beta_csi2=float(b2),
        low_papr_n_id=int(sid) if trans else None,
    )
