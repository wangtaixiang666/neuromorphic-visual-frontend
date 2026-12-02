# 第四阶段：把前三阶段映射到漏积分放电（LIF）脉冲网络，并核算事件驱动代价
import numpy as np
from scipy import ndimage
from surround import feature_maps

SYN_PJ = 23.6   # 一次突触事件（Loihi 类数字神经元核，45 nm 量级）
MAC_PJ = 4.6    # 一次乘加（45 nm CMOS）


def event_stream(gray, n_steps=8, max_shift=1.6, contrast=0.09, seed=0):
    # 用微扫视模拟 DVS：对数亮度的帧间变化超过阈值处发放 ON/OFF 事件
    rng = np.random.default_rng(seed)
    log_i = np.log(gray.astype(np.float32) + 1e-3)
    events, frames, prev = [], [], log_i
    for _ in range(n_steps):
        dy, dx = rng.uniform(-max_shift, max_shift, 2)
        cur = ndimage.shift(log_i, (dy, dx), order=1, mode="nearest")
        d = cur - prev
        events.append(np.where(np.abs(d) > contrast, np.sign(d), 0).astype(np.float32))
        frames.append((float(dy), float(dx)))
        prev = cur
    return events, frames


def lif_layer(events, atoms, kern, thr=1.3, decay=0.75, alpha=0.35,
              relay_thr=1.0, relay_w=0.35, keep_trace=False):
    # 两层脉冲实现：ON/OFF 中继群 + 字典特征群（含 DoG 横向抑制）
    p = int(np.sqrt(atoms.shape[0]))
    h, w = events[0].shape
    v = np.zeros((h - p + 1, w - p + 1, atoms.shape[1]), np.float32)
    v_on = np.zeros((h, w), np.float32)
    v_off = np.zeros((h, w), np.float32)
    acc = np.zeros((h, w), np.float32)
    rates, trace = [], []
    n_feat = n_relay = 0

    for ev in events:
        v = decay * v + np.maximum(feature_maps(ev, atoms, stride=1, rectify=False), 0)
        spk = (v > thr).astype(np.float32)
        lat = np.stack([ndimage.convolve(spk[..., i], kern, mode="nearest")
                        for i in range(spk.shape[-1])], -1)
        v -= alpha * np.maximum(lat, 0) * thr
        spk = (v > thr).astype(np.float32)
        v = np.maximum(v - spk * thr, 0)

        # 中继群：ON/OFF 通路直接积分事件，弥补字典的带通特性
        v_on = decay * v_on + np.maximum(ev, 0)
        v_off = decay * v_off + np.maximum(-ev, 0)
        s_on = (v_on > relay_thr).astype(np.float32)
        s_off = (v_off > relay_thr).astype(np.float32)
        v_on -= s_on * relay_thr
        v_off -= s_off * relay_thr

        count = spk.sum(-1)
        acc[p // 2:p // 2 + count.shape[0], p // 2:p // 2 + count.shape[1]] += count
        acc += relay_w * ndimage.gaussian_filter(s_on + s_off, 1.5)
        n_feat += int(spk.sum())
        n_relay += int(s_on.sum() + s_off.sum())
        rates.append(float(spk.mean() + s_on.mean() + s_off.mean()))
        if keep_trace:
            trace.append(acc.copy())

    out = {"acc": acc, "rates": np.array(rates), "n_feat_spk": n_feat,
           "n_relay_spk": n_relay, "n_events": int(sum((e != 0).sum() for e in events))}
    if keep_trace:
        out["trace"] = trace
    return out


def energy_budget(gray, atoms, n_events, n_feat_spk, n_relay_spk, n_steps, lateral_fanout=25):
    # 同一段事件序列上，脉冲实现与逐帧卷积实现的计算量/能耗核算
    p2 = atoms.shape[0]
    n_map = atoms.shape[1]
    dense_macs = n_steps * gray.size * n_map * p2   # 逐帧卷积，共 n_steps 帧
    snn_syn = (n_events * n_map * p2             # 输入事件抵达特征群的突触
               + n_feat_spk * lateral_fanout     # 横向连接
               + n_relay_spk)                    # 中继群到显著图
    return {
        "dense_macs": float(dense_macs),
        "snn_syn_ops": float(snn_syn),
        "ops_ratio": float(snn_syn / dense_macs),
        "ann_mJ": float(dense_macs * MAC_PJ * 1e-9),
        "snn_mJ": float(snn_syn * SYN_PJ * 1e-9),
        "energy_ratio": float(snn_syn * SYN_PJ / (dense_macs * MAC_PJ)),
    }
