"""接收前端的升余弦常数及 normal CP 符号时刻。

来自 srsRAN release_24_10 port_channel_estimator_average_impl.cpp，
Copyright 2021-2024 Software Radio Systems Limited, AGPL-3.0-or-later。
沿用原 rfai_sch._rx_dsp 的常数和计算顺序。
"""
from ..common.backend import xp as cp

_RC = (-.0641253,-.0660711,-.0611526,-.0485918,-.0281126,0.,.0348830,.0751249,
       .1188406,.1637874,.2075139,.2475302,.2814857,.3073415,.3235207,.3290274,
       .3235207,.3073415,.2814857,.2475302,.2075139,.1637874,.1188406,.0751249,
       .0348830,0.,-.0281126,-.0485918,-.0611526,-.0660711,-.0641253)

def _symbol_epochs(numerology):
    # 按 TS 38.211 normal CP，用有效 OFDM 符号时长归一化 CP。
    # 子帧内 0 和 7*2**mu 处为长 CP；这里只计算当前 slot 内的符号。
    normal = 144/2048
    long_extra = (16*(1 << numerology))/2048
    epochs = []
    current = 0.
    for l in range(14):
        current += normal + (long_extra if l % (7*(1 << numerology)) == 0 else 0.)
        epochs.append(current)
        current += 1.
    return cp.asarray(epochs, dtype=cp.float32)
