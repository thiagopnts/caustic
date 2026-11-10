#include "shim.h"
#include <srt.h>
#include <stdbool.h>
#include <string.h>

_Static_assert(sizeof(SRTSOCKET) == sizeof(int32_t), "socket ABI changed");
_Static_assert(sizeof(SRT_EPOLL_EVENT) == 2 * sizeof(int32_t), "epoll ABI changed");
_Static_assert(offsetof(SRT_EPOLL_EVENT, events) == sizeof(int32_t), "epoll ABI changed");

size_t lsrt_stats_size(void) { return sizeof(LsrtStats); }
size_t lsrt_stats_alignment(void) { return _Alignof(LsrtStats); }

int lsrt_set_bool(SRTSOCKET socket, int option, int value) {
    bool enabled = value != 0;
    return srt_setsockflag(socket, (SRT_SOCKOPT)option, &enabled, sizeof(enabled));
}

int lsrt_get_bool(SRTSOCKET socket, int option, int *value) {
    bool enabled = false;
    int size = sizeof(enabled);
    int result = srt_getsockflag(socket, (SRT_SOCKOPT)option, &enabled, &size);
    if (result == 0) *value = enabled;
    return result;
}

int lsrt_disable_linger(SRTSOCKET socket) {
    struct linger value = {0, 0};
    return srt_setsockflag(socket, SRTO_LINGER, &value, sizeof(value));
}

int lsrt_set_crypto_mode(SRTSOCKET socket, int mode) {
#ifdef ENABLE_AEAD_API_PREVIEW
    return srt_setsockflag(socket, SRTO_CRYPTOMODE, &mode, sizeof(mode));
#else
    (void)socket;
    return mode == 0 || mode == 1 ? 0 : -2;
#endif
}

int lsrt_get_crypto_mode(SRTSOCKET socket, int *mode) {
    int size = sizeof(*mode);
#ifdef ENABLE_AEAD_API_PREVIEW
    return srt_getsockflag(socket, SRTO_CRYPTOMODE, mode, &size);
#else
    int state = 0;
    int result = srt_getsockflag(socket, SRTO_KMSTATE, &state, &size);
    if (result == 0) *mode = state == SRT_KM_S_UNSECURED ? 0 : 1;
    return result;
#endif
}

int lsrt_set_max_rexmit_bw(SRTSOCKET socket, int64_t bandwidth) {
#ifdef ENABLE_MAXREXMITBW
    return srt_setsockflag(socket, SRTO_MAXREXMITBW, &bandwidth, sizeof(bandwidth));
#else
    (void)socket;
    return bandwidth <= 0 ? 0 : -2;
#endif
}

int lsrt_send(SRTSOCKET socket, const unsigned char *buffer, int length,
              int ttl, int inorder, int64_t source_time) {
    SRT_MSGCTRL control;
    srt_msgctrl_init(&control);
    control.msgttl = ttl;
    control.inorder = inorder;
    control.srctime = source_time;
    return srt_sendmsg2(socket, (const char *)buffer, length, &control);
}

int lsrt_recv(SRTSOCKET socket, unsigned char *buffer, int length,
              int32_t *sequence, int32_t *message, int *boundary) {
    SRT_MSGCTRL control;
    srt_msgctrl_init(&control);
    int result = srt_recvmsg2(socket, (char *)buffer, length, &control);
    if (result >= 0) {
        *sequence = control.pktseq;
        *message = control.msgno;
        *boundary = control.boundary;
    }
    return result;
}

static uint64_t count(int64_t value) { return value < 0 ? 0 : (uint64_t)value; }
static uint64_t payload(uint64_t bytes, uint64_t packets) {
    uint64_t overhead = packets * 44;
    return bytes > overhead ? bytes - overhead : 0;
}

int lsrt_stats(SRTSOCKET socket, int clear, int instantaneous, LsrtStats *out) {
    SRT_TRACEBSTATS stats;
    memset(&stats, 0, sizeof(stats));
    memset(out, 0, sizeof(*out));
    if (srt_bistats(socket, &stats, clear, instantaneous) == SRT_ERROR) return -1;

#define PICK(name) (clear ? stats.name : stats.name##Total)
    out->duration_us = stats.msTimeStamp * 1000;
    out->sent_packets = count(PICK(pktSent));
    out->sent_total_bytes = PICK(byteSent);
    out->sent_bytes = payload(out->sent_total_bytes, out->sent_packets);
    out->sent_unique_packets = count(PICK(pktSentUnique));
    out->sent_unique_total_bytes = PICK(byteSentUnique);
    out->sent_unique_bytes = payload(out->sent_unique_total_bytes, out->sent_unique_packets);
    out->retrans_packets = count(PICK(pktRetrans));
    out->retrans_total_bytes = PICK(byteRetrans);
    out->retrans_bytes = payload(out->retrans_total_bytes, out->retrans_packets);
    out->recv_packets = count(PICK(pktRecv));
    out->recv_total_bytes = PICK(byteRecv);
    out->recv_bytes = payload(out->recv_total_bytes, out->recv_packets);
    out->recv_unique_packets = count(PICK(pktRecvUnique));
    out->recv_unique_total_bytes = PICK(byteRecvUnique);
    out->recv_unique_bytes = payload(out->recv_unique_total_bytes, out->recv_unique_packets);
    out->recv_retrans = count(stats.pktRcvRetrans);
    out->lost_packets = count(PICK(pktSndLoss));
    out->recv_loss = count(PICK(pktRcvLoss));
    out->recv_loss_bytes = PICK(byteRcvLoss);
    out->send_loss_rate = out->sent_packets ? 100.0 * out->lost_packets / out->sent_packets : 0;
    out->sent_acks = count(PICK(pktSentACK));
    out->sent_naks = count(PICK(pktSentNAK));
    out->recv_acks = count(PICK(pktRecvACK));
    out->recv_naks = count(PICK(pktRecvNAK));
    out->recv_dropped = count(PICK(pktRcvDrop));
    out->recv_drop_total_bytes = PICK(byteRcvDrop);
    out->recv_dropped_bytes = payload(out->recv_drop_total_bytes, out->recv_dropped);
    out->recv_loss_rate = out->recv_packets + out->recv_dropped
        ? 100.0 * out->recv_dropped / (out->recv_packets + out->recv_dropped) : 0;
    out->recv_undecrypt = count(PICK(pktRcvUndecrypt));
    out->recv_undecrypt_bytes = PICK(byteRcvUndecrypt);
    out->recv_undecrypt_total_bytes = out->recv_undecrypt_bytes + out->recv_undecrypt * 44;
    out->sent_dropped = count(PICK(pktSndDrop));
    out->sent_drop_total_bytes = PICK(byteSndDrop);
    out->sent_dropped_bytes = payload(out->sent_drop_total_bytes, out->sent_dropped);
    out->snd_duration_us = PICK(usSndDuration);
    out->snd_filter_extra = count(PICK(pktSndFilterExtra));
    out->rcv_filter_extra = count(PICK(pktRcvFilterExtra));
    out->rcv_filter_supply = count(PICK(pktRcvFilterSupply));
    out->rcv_filter_loss = count(PICK(pktRcvFilterLoss));
#undef PICK

    out->recv_belated = count(stats.pktRcvBelated);
    out->rcv_avg_belated_time_us = (int64_t)(stats.pktRcvAvgBelatedTime * 1000);
    out->mbps_send_rate = clear ? stats.mbpsSendRate : 0;
    out->mbps_recv_rate = clear ? stats.mbpsRecvRate : 0;
    out->rtt_us = (int64_t)(stats.msRTT * 1000);
    out->negotiated_latency_us = (int64_t)stats.msRcvTsbPdDelay * 1000;
    out->rtt_factor = out->negotiated_latency_us
        ? (double)out->rtt_us / out->negotiated_latency_us : 0;
    out->flight_size = count(stats.pktFlightSize);
    out->flow_window = count(stats.pktFlowWindow);
    out->send_buf_packets = count(stats.pktSndBuf);
    out->send_buf_bytes = payload(count(stats.byteSndBuf), out->send_buf_packets);
    out->recv_buf_packets = count(stats.pktRcvBuf);
    out->recv_buf_bytes = count(stats.byteRcvBuf);
    int packet_size = stats.byteMSS > 0 ? stats.byteMSS : 1;
    out->send_buf_available = count(stats.byteAvailSndBuf) / packet_size;
    out->recv_buf_available = count(stats.byteAvailRcvBuf) / packet_size;
    out->estimated_bandwidth = (uint32_t)(stats.mbpsBandwidth * 1000000 / 8 / packet_size);
    out->pkt_send_period_us = (int64_t)stats.usPktSndPeriod;
    out->mbps_max_bw = stats.mbpsMaxBW;
    out->ms_snd_buf = stats.msSndBuf;
    out->ms_rcv_buf = stats.msRcvBuf;
    out->congestion_window = count(stats.pktCongestionWindow);
    out->reorder_tolerance = stats.pktReorderTolerance;
    out->reorder_distance = stats.pktReorderDistance;
    out->negotiated_mss = stats.byteMSS;
    out->ms_snd_tsbpd_delay_us = (int64_t)stats.msSndTsbPdDelay * 1000;
    out->ms_rcv_tsbpd_delay_us = (int64_t)stats.msRcvTsbPdDelay * 1000;
    int size = sizeof(out->snd_km_state);
    srt_getsockflag(socket, SRTO_SNDKMSTATE, &out->snd_km_state, &size);
    size = sizeof(out->rcv_km_state);
    srt_getsockflag(socket, SRTO_RCVKMSTATE, &out->rcv_km_state, &size);
    return 0;
}
