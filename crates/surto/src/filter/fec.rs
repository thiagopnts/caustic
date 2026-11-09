//! The XOR FEC sender and receiver engine.

use std::collections::HashSet;

use super::{Config, EXTRA_HEADER_SIZE, Layout};
use crate::seq::Number;

/// Maximum number of FEC matrix series the receiver tracks; older groups are
/// discarded.
const FEC_MAX_RCV_HISTORY: usize = 10;

/// Signed 31-bit offset from `base` to `s`.
fn seq_diff(base: u32, s: u32) -> i32 {
    Number::new(base).distance(Number::new(s))
}

/// `base + offset` with 31-bit wrapping.
fn seq_add(base: u32, offset: u32) -> u32 {
    Number::new(base).add(offset).value()
}

/// A packet recovered by FEC XOR rebuild.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecoveredPacket {
    /// Sequence number of the recovered packet.
    pub seq_no: u32,
    /// Recovered timestamp.
    pub timestamp: u32,
    /// Recovered encryption key flag.
    pub enc_flag: u8,
    /// Whether to mark the packet retransmitted (always `false` for FEC).
    pub retransmitted: bool,
    /// Recovered payload.
    pub payload: Vec<u8>,
}

/// XOR accumulation state for one FEC group (row or column).
#[derive(Clone, Debug)]
struct FecGroup {
    base: u32,
    step: usize,
    collected: usize,
    has_fec: bool,
    length_clip: u16,
    flag_clip: u8,
    timestamp_clip: u32,
    payload_clip: Vec<u8>,
    /// Receiver-only: whether irrecoverable losses have already been collected.
    dismissed: bool,
}

impl FecGroup {
    fn new(base: u32, step: usize, payload_size: usize) -> FecGroup {
        FecGroup {
            base,
            step,
            collected: 0,
            has_fec: false,
            length_clip: 0,
            flag_clip: 0,
            timestamp_clip: 0,
            payload_clip: vec![0u8; payload_size],
            dismissed: false,
        }
    }

    fn reset(&mut self, new_base: u32) {
        self.base = new_base;
        self.collected = 0;
        self.has_fec = false;
        self.length_clip = 0;
        self.flag_clip = 0;
        self.timestamp_clip = 0;
        self.payload_clip.fill(0);
    }

    /// XORs a packet's metadata and payload into the accumulator (short
    /// payloads are implicitly zero-padded).
    fn clip_data(&mut self, length: u16, flags: u8, timestamp: u32, payload: &[u8]) {
        self.length_clip ^= length;
        self.flag_clip ^= flags;
        self.timestamp_clip ^= timestamp;
        let n = payload.len().min(self.payload_clip.len());
        for (dst, &src) in self.payload_clip[..n].iter_mut().zip(&payload[..n]) {
            *dst ^= src;
        }
    }

    fn clip_packet(
        &mut self,
        payload_len: usize,
        enc_flag: u8,
        timestamp: u32,
        payload: &[u8],
    ) {
        self.clip_data(payload_len as u16, enc_flag, timestamp, payload);
    }

    /// Clips an FEC control packet (whose payload starts with the 4-byte FEC
    /// header) into the group, for receiver rebuild.
    fn clip_fec_packet(&mut self, timestamp: u32, fec_payload: &[u8]) {
        if fec_payload.len() < EXTRA_HEADER_SIZE {
            return;
        }
        let flag_clip = fec_payload[1];
        let length_clip = u16::from_be_bytes([fec_payload[2], fec_payload[3]]);
        self.clip_data(
            length_clip,
            flag_clip,
            timestamp,
            &fec_payload[EXTRA_HEADER_SIZE..],
        );
    }
}

// ===========================================================================
// Sender
// ===========================================================================

/// Generates FEC control packets from a stream of data packets.
pub struct FecSender {
    cfg: Config,
    payload_size: usize,
    row: FecGroup,
    cols: Vec<FecGroup>,
    snd_base: u32,
    last_seq_no: u32,
    pending_fec: Vec<PendingFec>,
}

struct PendingFec {
    data: Vec<u8>,
    group_index: i8,
    timestamp: u32,
    seq_no: u32,
}

impl FecSender {
    /// Creates a sender for `cfg`, with `payload_size` the maximum data payload
    /// per packet and `isn` the initial sequence number.
    pub fn new(cfg: Config, payload_size: usize, isn: u32) -> FecSender {
        let mut s = FecSender {
            cfg,
            payload_size,
            row: FecGroup::new(isn, 1, payload_size),
            cols: Vec::new(),
            snd_base: isn,
            last_seq_no: isn,
            pending_fec: Vec::new(),
        };
        if cfg.rows > 1 {
            s.cols = vec![FecGroup::new(isn, 1, payload_size); cfg.cols as usize];
            s.configure_columns(isn);
        }
        s
    }

    fn size_row(&self) -> usize {
        self.cfg.cols as usize
    }
    fn size_col(&self) -> usize {
        self.cfg.rows as usize
    }
    fn matrix_size(&self) -> usize {
        self.cfg.cols as usize * self.cfg.rows as usize
    }

    fn configure_columns(&mut self, isn: u32) {
        let cols = self.cfg.cols as usize;
        let step = self.size_row();
        if self.cfg.layout == Layout::Even {
            for i in 0..cols {
                let base = seq_add(isn, i as u32);
                self.cols[i] = FecGroup::new(base, step, self.payload_size);
            }
            return;
        }
        // Staircase: column bases staggered by (1 + size_row) per column.
        let mut offset = 0usize;
        for i in 0..cols {
            let base = seq_add(isn, offset as u32);
            self.cols[i] = FecGroup::new(base, step, self.payload_size);
            if i % self.cfg.rows as usize == self.cfg.rows as usize - 1 {
                offset = i + 1;
            } else {
                offset += 1 + step;
            }
        }
    }

    /// Clips a data packet into its row and column groups. Must be called for
    /// each data packet in sequence order. Afterwards, drain any emitted FEC
    /// packets via [`FecSender::pack_control_packet`].
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(sequence = seq_no, bytes = payload.len())
        )
    )]
    pub fn feed_source(
        &mut self,
        seq_no: u32,
        timestamp: u32,
        enc_flag: u8,
        payload: &[u8],
    ) {
        self.pending_fec.clear();
        self.last_seq_no = seq_no;

        let size_row = self.size_row();
        let size_col = self.size_col();
        let mut base_off = seq_diff(self.snd_base, seq_no);

        if base_off >= size_row as i32 {
            self.reset_row_for_next();
            base_off = seq_diff(self.snd_base, seq_no);
        }

        self.row
            .clip_packet(payload.len(), enc_flag, timestamp, payload);
        self.row.collected += 1;

        // Column feeding (only for 2D configs).
        if size_col >= 2 && !self.cols.is_empty() {
            let vert_gx = base_off % size_row as i32;
            if vert_gx >= 0 && (vert_gx as usize) < self.cols.len() {
                let gx = vert_gx as usize;
                let vert_off = seq_diff(self.cols[gx].base, seq_no);
                if vert_off >= 0 {
                    let vert_pos = vert_off as usize / size_row;
                    if vert_pos >= size_col {
                        self.reset_column_for_next(gx);
                    }
                    self.cols[gx].clip_packet(
                        payload.len(),
                        enc_flag,
                        timestamp,
                        payload,
                    );
                    self.cols[gx].collected += 1;
                }
            }
        }

        // Emit ready groups — VERTICAL first, then HORIZONTAL (a row reset
        // would shift the base used to index the column).
        if size_col >= 2 && !self.cols.is_empty() {
            let vert_gx = base_off % size_row as i32;
            if vert_gx >= 0
                && (vert_gx as usize) < self.cols.len()
                && self.cols[vert_gx as usize].collected >= size_col
            {
                let gx = vert_gx as usize;
                self.emit_fec(false, gx, gx as i8, seq_no);
                self.reset_column_for_next(gx);
            }
        }

        if self.row.collected >= size_row {
            if !self.cfg.cols_only {
                self.emit_fec(true, 0, -1, seq_no);
            }
            self.reset_row_for_next();
        }
    }

    /// Builds an FEC control packet from a completed group, sharing the last
    /// data packet's sequence number (FEC packets don't consume a new one).
    fn emit_fec(&mut self, is_row: bool, col_idx: usize, group_index: i8, last_seq: u32) {
        let mut data = vec![0u8; EXTRA_HEADER_SIZE + self.payload_size];
        let timestamp;
        {
            let g = if is_row {
                &self.row
            } else {
                &self.cols[col_idx]
            };
            data[0] = group_index as u8;
            data[1] = g.flag_clip;
            data[2..4].copy_from_slice(&g.length_clip.to_be_bytes());
            data[EXTRA_HEADER_SIZE..].copy_from_slice(&g.payload_clip);
            timestamp = g.timestamp_clip;
        }
        self.pending_fec.push(PendingFec {
            data,
            group_index,
            timestamp,
            seq_no: last_seq,
        });
    }

    fn reset_row_for_next(&mut self) {
        let new_base = seq_add(self.row.base, self.size_row() as u32);
        self.row.reset(new_base);
        self.snd_base = new_base;
    }

    fn reset_column_for_next(&mut self, col_idx: usize) {
        let new_base = seq_add(self.cols[col_idx].base, self.matrix_size() as u32);
        self.cols[col_idx].reset(new_base);
    }

    /// Returns the next pending FEC packet, if any: `(payload, group_index,
    /// seq_no, timestamp)`. Call repeatedly after [`FecSender::feed_source`].
    pub fn pack_control_packet(&mut self) -> Option<(Vec<u8>, i8, u32, u32)> {
        if self.pending_fec.is_empty() {
            return None;
        }
        let p = self.pending_fec.remove(0);
        Some((p.data, p.group_index, p.seq_no, p.timestamp))
    }

    /// The sequence number of the last data packet fed.
    pub fn last_seq_no(&self) -> u32 {
        self.last_seq_no
    }
}

// ===========================================================================
// Receiver
// ===========================================================================

/// Which dimension a group belongs to, for recursive rebuild.
#[derive(Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
enum Dim {
    Row,
    Col,
}

/// The recovery context of a rebuilt group.
#[derive(Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
enum GroupType {
    Horiz,
    Vert,
    /// Row-only config — no cross dimension.
    Single,
}

/// Processes incoming packets and recovers lost packets via FEC.
pub struct FecReceiver {
    cfg: Config,
    payload_size: usize,
    row_groups: Vec<FecGroup>,
    /// Deque of column groups: `[series0 col0..colN, series1 col0..colN, ...]`.
    col_groups: Vec<FecGroup>,
    col_series: i32,
    col_base_isn: u32,
    cells: HashSet<u32>,
    cell_base: u32,
    rebuilt: Vec<RecoveredPacket>,
    /// Number of packets recovered by FEC.
    supplied: u64,
    /// Number of FEC control packets received.
    extra: u64,
}

impl FecReceiver {
    /// Creates a receiver for `cfg`, `payload_size`, and initial sequence
    /// number `isn`.
    pub fn new(cfg: Config, payload_size: usize, isn: u32) -> FecReceiver {
        let mut r = FecReceiver {
            cfg,
            payload_size,
            row_groups: Vec::new(),
            col_groups: Vec::new(),
            col_series: 0,
            col_base_isn: isn,
            cells: HashSet::new(),
            cell_base: isn,
            rebuilt: Vec::new(),
            supplied: 0,
            extra: 0,
        };

        let initial_rows = if cfg.rows > 1 {
            cfg.rows as usize + 1
        } else {
            2
        };
        for i in 0..initial_rows {
            let base = seq_add(isn, (i * cfg.cols as usize) as u32);
            r.row_groups.push(FecGroup::new(base, 1, payload_size));
        }

        if cfg.rows > 1 {
            r.col_base_isn = isn;
            r.extend_column_series(isn);
        }
        r
    }

    /// Packets recovered by FEC so far.
    pub fn supplied(&self) -> u64 {
        self.supplied
    }
    /// FEC control packets received so far.
    pub fn extra(&self) -> u64 {
        self.extra
    }

    fn size_row(&self) -> usize {
        self.cfg.cols as usize
    }
    fn size_col(&self) -> usize {
        self.cfg.rows as usize
    }
    fn matrix_size(&self) -> usize {
        self.cfg.cols as usize * self.cfg.rows as usize
    }

    fn extend_column_series(&mut self, series_base: u32) {
        let cols = self.cfg.cols as usize;
        let step = self.cfg.cols as usize;
        if self.cfg.layout == Layout::Even {
            for i in 0..cols {
                let base = seq_add(series_base, i as u32);
                self.col_groups
                    .push(FecGroup::new(base, step, self.payload_size));
            }
        } else {
            let mut offset = 0usize;
            for i in 0..cols {
                let base = seq_add(series_base, offset as u32);
                self.col_groups
                    .push(FecGroup::new(base, step, self.payload_size));
                if i % self.cfg.rows as usize == self.cfg.rows as usize - 1 {
                    offset = i + 1;
                } else {
                    offset += 1 + cols;
                }
            }
        }
        self.col_series += 1;
    }

    /// Processes an incoming packet.
    ///
    /// Returns the packets recovered, the sequence numbers to NAK (per the ARQ
    /// level), and whether this is a data packet to deliver (`true`) versus an
    /// FEC control packet (`false`). A `msg_no` of 0 marks an FEC packet.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(sequence = seq_no, bytes = payload.len())
        )
    )]
    pub fn receive(
        &mut self,
        seq_no: u32,
        timestamp: u32,
        enc_flag: u8,
        msg_no: u32,
        payload: &[u8],
    ) -> (Vec<RecoveredPacket>, Vec<u32>, bool) {
        self.rebuilt.clear();
        self.check_large_drop(seq_no);

        let mut loss_report: Vec<u32> = Vec::new();

        if msg_no == 0 {
            // FEC control packet.
            self.extra += 1;
            if payload.len() < EXTRA_HEADER_SIZE {
                return (std::mem::take(&mut self.rebuilt), loss_report, false);
            }
            let colx = payload[0] as i8;
            if colx == -1 {
                self.hang_horizontal_fec(seq_no, timestamp, payload);
            } else {
                self.hang_vertical_fec(seq_no, timestamp, payload);
                let col_losses = self.dismiss_old_columns(seq_no);
                if !col_losses.is_empty() && self.cfg.arq == super::ArqLevel::OnReq {
                    loss_report.extend(col_losses);
                }
            }
            let row_losses = self.collect_loss_report();
            loss_report.extend(row_losses);
            return (std::mem::take(&mut self.rebuilt), loss_report, false);
        }

        // Data packet: drop duplicates / already-past sequences.
        let cell_off = seq_diff(self.cell_base, seq_no);
        if cell_off < 0 || self.cells.contains(&seq_no) {
            return (Vec::new(), Vec::new(), true);
        }

        self.mark_cell(seq_no);
        let ok_h = self.hang_horizontal_data(seq_no, timestamp, enc_flag, payload);

        let mut ok_v = true;
        if self.cfg.rows > 1 {
            ok_v = self.hang_vertical_data(seq_no, timestamp, enc_flag, payload);
            let col_losses = self.dismiss_old_columns(seq_no);
            if !col_losses.is_empty() && self.cfg.arq == super::ArqLevel::OnReq {
                loss_report = col_losses;
            }
        }

        if !ok_h && !ok_v {
            self.unmark_cell(seq_no);
        }

        (std::mem::take(&mut self.rebuilt), loss_report, true)
    }

    fn hang_horizontal_data(
        &mut self,
        seq_no: u32,
        timestamp: u32,
        enc_flag: u8,
        payload: &[u8],
    ) -> bool {
        let size_row = self.size_row();
        let row_idx = match self.get_row_group_index(seq_no) {
            Some(i) => i,
            None => return false,
        };
        self.row_groups[row_idx].clip_packet(payload.len(), enc_flag, timestamp, payload);
        self.row_groups[row_idx].collected += 1;

        let g = &self.row_groups[row_idx];
        if g.has_fec
            && g.collected == size_row - 1
            && let Some(lost) = self.find_lost_in_row(row_idx)
        {
            let tp = if self.cfg.rows <= 1 {
                GroupType::Single
            } else {
                GroupType::Horiz
            };
            self.rebuild(Dim::Row, row_idx, lost, tp);
        }
        true
    }

    fn hang_horizontal_fec(&mut self, seq_no: u32, timestamp: u32, fec_payload: &[u8]) {
        let size_row = self.size_row();
        let row_idx = match self.get_row_group_index(seq_no) {
            Some(i) => i,
            None => return,
        };
        if self.row_groups[row_idx].has_fec {
            return;
        }
        self.row_groups[row_idx].has_fec = true;
        self.row_groups[row_idx].clip_fec_packet(timestamp, fec_payload);

        if self.row_groups[row_idx].collected == size_row - 1
            && let Some(lost) = self.find_lost_in_row(row_idx)
        {
            let tp = if self.cfg.rows <= 1 {
                GroupType::Single
            } else {
                GroupType::Horiz
            };
            self.rebuild(Dim::Row, row_idx, lost, tp);
        }
    }

    fn hang_vertical_data(
        &mut self,
        seq_no: u32,
        timestamp: u32,
        enc_flag: u8,
        payload: &[u8],
    ) -> bool {
        let size_col = self.size_col();
        let col_idx = match self.get_column_group_index(seq_no) {
            Some(i) => i,
            None => return false,
        };
        self.col_groups[col_idx].clip_packet(payload.len(), enc_flag, timestamp, payload);
        self.col_groups[col_idx].collected += 1;

        let g = &self.col_groups[col_idx];
        if g.has_fec
            && g.collected == size_col - 1
            && let Some(lost) = self.find_lost_in_column(col_idx)
        {
            self.rebuild(Dim::Col, col_idx, lost, GroupType::Vert);
        }
        true
    }

    fn hang_vertical_fec(&mut self, seq_no: u32, timestamp: u32, fec_payload: &[u8]) {
        let size_col = self.size_col();
        let col_idx = match self.get_column_group_index(seq_no) {
            Some(i) => i,
            None => return,
        };
        if self.col_groups[col_idx].has_fec {
            return;
        }
        self.col_groups[col_idx].has_fec = true;
        self.col_groups[col_idx].clip_fec_packet(timestamp, fec_payload);

        if self.col_groups[col_idx].collected == size_col - 1
            && let Some(lost) = self.find_lost_in_column(col_idx)
        {
            self.rebuild(Dim::Col, col_idx, lost, GroupType::Vert);
        }
    }

    /// Recovers a lost packet from a completed group, then attempts recursive
    /// recovery in the opposite dimension.
    fn rebuild(&mut self, dim: Dim, idx: usize, seq_no: u32, tp: GroupType) {
        let rp = {
            let g = match dim {
                Dim::Row => &self.row_groups[idx],
                Dim::Col => &self.col_groups[idx],
            };
            let length = g.length_clip as usize;
            if length > self.payload_size {
                return; // corrupted; skip
            }
            RecoveredPacket {
                seq_no,
                timestamp: g.timestamp_clip,
                enc_flag: g.flag_clip,
                retransmitted: false,
                payload: g.payload_clip[..length].to_vec(),
            }
        };

        self.rebuilt.push(rp.clone());
        self.supplied += 1;
        self.mark_cell(seq_no);

        match tp {
            GroupType::Single => {}
            GroupType::Horiz => self.cross_rebuild_vertical(seq_no, &rp),
            GroupType::Vert => self.cross_rebuild_horizontal(seq_no, &rp),
        }
    }

    fn cross_rebuild_horizontal(&mut self, seq_no: u32, rp: &RecoveredPacket) {
        let size_row = self.size_row();
        let row_idx = match self.get_row_group_index(seq_no) {
            Some(i) => i,
            None => return,
        };
        self.row_groups[row_idx].clip_packet(
            rp.payload.len(),
            rp.enc_flag,
            rp.timestamp,
            &rp.payload,
        );
        self.row_groups[row_idx].collected += 1;

        let g = &self.row_groups[row_idx];
        if g.has_fec
            && g.collected == size_row - 1
            && let Some(lost) = self.find_lost_in_row(row_idx)
        {
            self.rebuild(Dim::Row, row_idx, lost, GroupType::Horiz);
        }
    }

    fn cross_rebuild_vertical(&mut self, seq_no: u32, rp: &RecoveredPacket) {
        let size_col = self.size_col();
        let col_idx = match self.get_column_group_index(seq_no) {
            Some(i) => i,
            None => return,
        };
        self.col_groups[col_idx].clip_packet(
            rp.payload.len(),
            rp.enc_flag,
            rp.timestamp,
            &rp.payload,
        );
        self.col_groups[col_idx].collected += 1;

        let g = &self.col_groups[col_idx];
        if g.has_fec
            && g.collected == size_col - 1
            && let Some(lost) = self.find_lost_in_column(col_idx)
        {
            self.rebuild(Dim::Col, col_idx, lost, GroupType::Vert);
        }
    }

    /// Returns the row-group index for `seq_no`, extending the window forward
    /// as needed, or `None` if out of range.
    fn get_row_group_index(&mut self, seq_no: u32) -> Option<usize> {
        if self.row_groups.is_empty() {
            return None;
        }
        let off = seq_diff(self.row_groups[0].base, seq_no);
        if off < 0 {
            return None;
        }
        let size_row = self.size_row();
        let row_idx = off as usize / size_row;
        if row_idx >= FEC_MAX_RCV_HISTORY * self.size_col() {
            return None;
        }
        while row_idx >= self.row_groups.len() {
            let next_base = seq_add(
                self.row_groups[self.row_groups.len() - 1].base,
                size_row as u32,
            );
            self.row_groups
                .push(FecGroup::new(next_base, 1, self.payload_size));
        }
        Some(row_idx)
    }

    /// Returns the column-group index for `seq_no`, extending series forward as
    /// needed, or `None` if out of range.
    fn get_column_group_index(&mut self, seq_no: u32) -> Option<usize> {
        if self.col_groups.is_empty() {
            return None;
        }
        let off = seq_diff(self.col_base_isn, seq_no);
        if off < 0 {
            return None;
        }
        let size_row = self.size_row();
        let matrix_size = self.matrix_size();
        let col_idx = off as usize % size_row;
        if col_idx >= self.cfg.cols as usize {
            return None;
        }
        let series = off as usize / matrix_size;

        let current_max_series = self.col_series - 1;
        if series as i32 > current_max_series {
            let needed = series as i32 - current_max_series;
            if self.col_series + needed > FEC_MAX_RCV_HISTORY as i32 {
                return None;
            }
            for _ in 0..needed {
                let next_series = self.col_series;
                let sbase = seq_add(
                    self.col_base_isn,
                    (next_series as usize * matrix_size) as u32,
                );
                self.extend_column_series(sbase);
            }
        }

        let first_series_off = seq_diff(self.col_base_isn, self.col_groups[0].base);
        let first_series = if first_series_off > 0 {
            first_series_off as usize / matrix_size
        } else {
            0
        };

        if series < first_series {
            return None; // already-erased series
        }
        let local_series = series - first_series;
        let g_idx = local_series * self.cfg.cols as usize + col_idx;
        if g_idx >= self.col_groups.len() {
            return None;
        }
        Some(g_idx)
    }

    fn find_lost_in_row(&self, idx: usize) -> Option<u32> {
        let base = self.row_groups[idx].base;
        for i in 0..self.size_row() {
            let s = seq_add(base, i as u32);
            if !self.cells.contains(&s) {
                return Some(s);
            }
        }
        None
    }

    fn find_lost_in_column(&self, idx: usize) -> Option<u32> {
        let base = self.col_groups[idx].base;
        let size_row = self.size_row();
        for i in 0..self.size_col() {
            let s = seq_add(base, (i * size_row) as u32);
            if !self.cells.contains(&s) {
                return Some(s);
            }
        }
        None
    }

    fn mark_cell(&mut self, seq_no: u32) {
        self.cells.insert(seq_no);
    }

    fn unmark_cell(&mut self, seq_no: u32) {
        self.cells.remove(&seq_no);
    }

    /// Dismisses old groups when packets arrive far ahead of the current state.
    fn check_large_drop(&mut self, seq_no: u32) {
        if self.row_groups.is_empty() {
            return;
        }
        let mut off = seq_diff(self.row_groups[0].base, seq_no);
        if off < 0 {
            return;
        }

        let mat = self.matrix_size();
        if mat > 0 && off as usize / mat >= FEC_MAX_RCV_HISTORY {
            self.full_reset(seq_no);
            return;
        }

        let threshold = if self.cfg.rows <= 1 {
            self.size_row() * 2
        } else {
            mat * 2
        } as i32;

        while off >= threshold && self.row_groups.len() > 1 {
            self.row_groups.remove(0);
            off = seq_diff(self.row_groups[0].base, seq_no);
            self.clean_cells();
        }

        // Trim old column series from the front of the deque.
        if self.cfg.rows > 1 {
            let min_history = if self.cfg.layout == Layout::Staircase {
                4
            } else {
                2
            };
            let n_cols = self.cfg.cols as usize;
            while self.col_series > min_history && self.col_groups.len() > n_cols {
                self.col_groups.drain(0..n_cols);
                self.col_series -= 1;
            }
        }
    }

    /// Clears all FEC state and reinitialises from a new base, after a jump
    /// exceeding the history window.
    fn full_reset(&mut self, seq_no: u32) {
        let row_size = self.size_row().max(1) as u32;
        let new_base = seq_no - (seq_no % row_size);

        self.row_groups.clear();
        self.row_groups
            .push(FecGroup::new(new_base, 1, self.payload_size));

        self.col_groups.clear();
        self.col_series = 0;
        self.col_base_isn = new_base;
        if self.cfg.rows > 1 {
            self.extend_column_series(new_base);
        }

        self.cells.clear();
    }

    /// After a column FEC/data packet, dismisses column groups the current
    /// sequence has passed, collecting their irrecoverable losses.
    fn dismiss_old_columns(&mut self, seq: u32) -> Vec<u32> {
        if self.col_groups.is_empty() {
            return Vec::new();
        }
        let mat = self.matrix_size();
        let mindist = if self.cfg.layout == Layout::Staircase {
            mat * 2
        } else {
            mat
        } as i32;

        let size_col = self.size_col();
        let size_row = self.size_row();
        let last_member_span = ((size_col - 1) * size_row) as i32;

        let mut losses = Vec::new();
        for i in 0..self.col_groups.len() {
            if self.col_groups[i].dismissed {
                continue;
            }
            let col_offset = seq_diff(self.col_groups[i].base, seq);
            if col_offset < mindist {
                continue;
            }
            if col_offset - last_member_span < 0 {
                continue; // seq hasn't passed the last member yet
            }
            self.col_groups[i].dismissed = true;
            let base = self.col_groups[i].base;
            let step = self.col_groups[i].step;
            for j in 0..size_col {
                let lseq = seq_add(base, (j * step) as u32);
                if !self.cells.contains(&lseq) {
                    losses.push(lseq);
                }
            }
        }
        losses
    }

    /// Returns sequence numbers to report as lost (ARQ-on-request only), using
    /// a look-back heuristic over the oldest row groups.
    fn collect_loss_report(&mut self) -> Vec<u32> {
        if self.cfg.arq != super::ArqLevel::OnReq {
            return Vec::new();
        }
        if self.row_groups.len() < 2 {
            return Vec::new();
        }

        let size_row = self.size_row();
        let last = &self.row_groups[self.row_groups.len() - 1];
        let latest_seq = seq_add(last.base, last.collected as u32);

        let current = self.row_groups.len() - 2;
        let mut past = current as i32 - 1;

        if past < 0 {
            // Only two rows: gate on progress through the second row.
            let progress = seq_diff(self.row_groups[1].base, latest_seq);
            if progress <= (size_row / 3) as i32 {
                return Vec::new();
            }
            past = 0;
        }

        let mut losses = Vec::new();
        let mut n_remove = 0usize;
        for i in 0..=(past as usize) {
            if self.row_groups[i].dismissed {
                n_remove += 1;
                continue;
            }
            let base = self.row_groups[i].base;
            for j in 0..size_row {
                let s = seq_add(base, j as u32);
                if !self.cells.contains(&s) {
                    losses.push(s);
                }
            }
            self.row_groups[i].dismissed = true;
            n_remove += 1;
        }

        if n_remove > 0 && n_remove < self.row_groups.len() {
            self.row_groups.drain(0..n_remove);
            self.clean_cells();
        }
        losses
    }

    fn clean_cells(&mut self) {
        if self.row_groups.is_empty() {
            return;
        }
        let new_base = self.row_groups[0].base;
        self.cells.retain(|&s| seq_diff(new_base, s) >= 0);
        self.cell_base = new_base;
    }
}
