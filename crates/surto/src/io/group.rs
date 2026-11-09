//! Socket groups provide redundant SRT links through one read/write interface.
//!
//! [`GroupMode::Broadcast`] sends on every member and deduplicates received
//! packets. [`GroupMode::Backup`] uses weighted standby links and replays buffered
//! messages after failover.
//!
//! Each member has a receive task. A periodic monitor updates link health and
//! backup stability. The member table lock is released before every async
//! operation on a connection.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::{Mutex, mpsc};
use tokio::task::JoinHandle;

use super::conn::Conn;
use super::dialer::{GroupDialParams, dial_grouped};
use crate::config::{Config, DEFAULT_PEER_IDLE_TIMEOUT, MIN_GROUP_STAB_TIMEOUT};
use crate::errors::Error;
use crate::seq::Number;

/// Interval between member health checks.
const MONITOR_INTERVAL: Duration = Duration::from_millis(100);
/// Maximum time for a pending member to finish connecting.
const PENDING_TIMEOUT: Duration = Duration::from_secs(5);
/// Retention period for broken members.
const BROKEN_RETENTION: Duration = Duration::from_secs(10);
/// Fan-in receive channel capacity.
const RECV_CHAN_CAP: usize = 256;
/// Maximum messages retained for backup failover replay.
const DEFAULT_SENDER_BUF_CAP: usize = 1000;

/// The redundancy strategy for a [`Group`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum GroupMode {
    /// Send every payload on all members; the receiver deduplicates by sequence
    /// number, delivering each packet once from whichever link arrives first.
    Broadcast,
    /// Use one active link with weighted standbys, failing over (with sender-
    /// buffer replay) when the active link degrades or breaks.
    Backup,
}

impl GroupMode {
    /// The wire group-type byte (handshake group extension): broadcast = 1,
    /// backup = 2 (libsrt `SRT_GTYPE_BROADCAST`/`SRT_GTYPE_BACKUP`).
    fn wire_type(self) -> u8 {
        match self {
            GroupMode::Broadcast => 1,
            GroupMode::Backup => 2,
        }
    }
}

impl std::fmt::Display for GroupMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            GroupMode::Broadcast => "broadcast",
            GroupMode::Backup => "backup",
        };
        f.write_str(s)
    }
}

/// A member connection's lifecycle status within a group (libsrt
/// `SRT_MEMBERSTATUS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemberStatus {
    /// Handshake in progress (added via [`Group::add_pending_conn`]).
    Pending,
    /// Connected, not yet activated.
    Idle,
    /// Actively sending/receiving.
    Running,
    /// Failed, disconnected, or closed.
    Broken,
}

impl std::fmt::Display for MemberStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            MemberStatus::Pending => "pending",
            MemberStatus::Idle => "idle",
            MemberStatus::Running => "running",
            MemberStatus::Broken => "broken",
        };
        f.write_str(s)
    }
}

/// Internal link stability state used in backup mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub(crate) enum BackupState {
    /// Connected, ready, not sending.
    Standby,
    /// Recently activated, still probing.
    ActiveFresh,
    /// Sending well.
    ActiveStable,
    /// Degraded (no response beyond the stability timeout).
    ActiveUnstable,
    /// Recovering from unstable.
    ActiveWary,
    /// Disconnected.
    Broken,
}

impl BackupState {
    /// Whether this state represents an active (sending) link.
    pub(crate) fn is_active(self) -> bool {
        matches!(
            self,
            BackupState::ActiveFresh
                | BackupState::ActiveStable
                | BackupState::ActiveUnstable
                | BackupState::ActiveWary
        )
    }
}

/// Per-member status returned by [`Group::members`]. Per-member RTT is available
/// through the connection's statistics.
#[derive(Clone, Copy, Debug)]
pub struct GroupMemberData {
    /// The caller-assigned token from [`Group::add_conn`].
    pub token: i32,
    /// The member's lifecycle status.
    pub member_state: MemberStatus,
    /// The member's activation weight (backup mode priority).
    pub weight: u16,
    /// The remote peer address, if known.
    pub peer_addr: Option<SocketAddr>,
}

/// Aggregate group statistics ([`Group::stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupStats {
    /// Total member connections.
    pub members: usize,
    /// Members in the Running state.
    pub active_members: usize,
    /// Total packets sent across all members.
    pub sent_packets: u64,
    /// Total packets delivered to the application (after dedup).
    pub recv_packets: u64,
    /// Packets discarded as duplicates during receive dedup.
    pub recv_dedups: u64,
}

/// A message retained for backup failover replay.
#[allow(dead_code)]
struct BufferedMsg {
    seq_no: Number,
    src_time: u32,
    data: Vec<u8>,
}

/// A connection and its link state within a group.
struct MemberConn {
    conn: Arc<Conn>,
    token: i32,
    weight: u16,
    status: MemberStatus,
    backup: BackupState,
    /// The peer's group id (0 = peer not group-aware), cached at registration.
    peer_group_id: u32,
    peer_addr: Option<SocketAddr>,
    /// When this member entered [`MemberStatus::Pending`].
    pending_since: Instant,
    /// Last time data was received or the member became active (backup stability).
    last_response: Instant,
    /// When this member became active (backup activation probing).
    active_since: Option<Instant>,
    /// When this member first became unstable.
    unstable_since: Option<Instant>,
    /// When this member entered the wary state.
    wary_since: Option<Instant>,
    /// Previous send-drop snapshot, for detecting new drops (backup stability).
    prev_drops: u64,
    /// When this member was marked broken (for delayed removal).
    broken_at: Option<Instant>,
    /// The member's receive task handle (aborted on removal/close).
    recv_task: Option<JoinHandle<()>>,
}

impl MemberConn {
    fn member_data(&self) -> GroupMemberData {
        GroupMemberData {
            token: self.token,
            member_state: self.status,
            weight: self.weight,
            peer_addr: self.peer_addr,
        }
    }
}

/// An item fanned in from a member's receive task.
#[non_exhaustive]
enum RecvItem {
    /// A delivered packet: its sequence number (dedup key) and payload.
    Data { pkt_seq: u32, data: Vec<u8> },
    /// A member's receive side closed (read returned `None`).
    Broken,
}

/// Shared group state behind an [`Arc`], cloned into the receive and monitor
/// tasks.
struct GroupInner {
    mode: GroupMode,
    group_id: u32,
    /// The group's coordinated send ISN; every dialed member adopts it so all
    /// members share one sequence space (libsrt `m_iLastSchedSeqNo`).
    group_isn: u32,
    /// Minimum backup-mode link stability timeout, microseconds (clamped at or
    /// above [`MIN_GROUP_STAB_TIMEOUT`]). Seeded from `Config::group_stab_timeout`
    /// on the first `connect`, overridable via [`Group::set_stability_timeout`].
    stab_timeout: AtomicU64,
    /// The member table. Its `!Send` guard must never cross an `.await`.
    members: StdMutex<Vec<MemberConn>>,
    /// Receive-dedup baseline (last delivered seq); `-1` = none yet
    /// (`SRT_SEQNO_NONE`).
    rcv_base_seq: AtomicI64,
    /// The group's current send scheduling sequence (the next seq a member should
    /// stamp); `-1` = unset. Updated after each successful send; used to align a
    /// freshly activated standby when the replay buffer is empty (libsrt
    /// `m_iLastSchedSeqNo`).
    last_sched_seq: AtomicI64,
    /// Set when the group is closing; receive/monitor tasks observe and exit.
    closing: AtomicBool,
    /// Wakes a pending read when the group closes.
    closed_notify: tokio::sync::Notify,
    sent_packets: AtomicU64,
    recv_packets: AtomicU64,
    recv_dedups: AtomicU64,
    /// Fan-in receive channel.
    recv_tx: mpsc::Sender<RecvItem>,
    recv_rx: Mutex<mpsc::Receiver<RecvItem>>,
    /// Serializes [`Group::write`] calls.
    write_mu: Mutex<()>,
    /// Backup-mode replay buffer.
    #[allow(dead_code)]
    replay: StdMutex<VecDeque<BufferedMsg>>,
    /// The background monitor task handle (aborted on close).
    monitor: StdMutex<Option<JoinHandle<()>>>,
}

/// A group of bonded SRT connections sharing one Read/Write interface.
///
/// ```no_run
/// # use surto::{Group, GroupMode, Config};
/// # async fn run(cfg: Config) -> Result<(), Box<dyn std::error::Error>> {
/// let group = Group::new(GroupMode::Broadcast);
/// group.connect("server-a:4200", &cfg, 1, 100).await?;
/// group.connect("server-b:4200", &cfg, 2, 50).await?;
/// group.write(b"payload").await?;
/// # Ok(()) }
/// ```
pub struct Group {
    inner: Arc<GroupInner>,
}

impl Group {
    /// Creates a new socket group in the given mode and starts its background
    /// monitor task. Must be called within a tokio runtime (like the rest of the
    /// io edge).
    pub fn new(mode: GroupMode) -> Group {
        // Group creation is infallible; fixed nonzero IDs are used if randomness is
        // unavailable.
        let group_id = crate::handshake::generate_socket_id().unwrap_or(0x0001_0001);
        let group_isn = crate::handshake::generate_isn().unwrap_or(0x0001_0000);

        let (recv_tx, recv_rx) = mpsc::channel(RECV_CHAN_CAP);
        let inner = Arc::new(GroupInner {
            mode,
            group_id,
            group_isn,
            stab_timeout: AtomicU64::new(MIN_GROUP_STAB_TIMEOUT.as_micros() as u64),
            members: StdMutex::new(Vec::new()),
            rcv_base_seq: AtomicI64::new(-1),
            last_sched_seq: AtomicI64::new(-1),
            closing: AtomicBool::new(false),
            closed_notify: tokio::sync::Notify::new(),
            sent_packets: AtomicU64::new(0),
            recv_packets: AtomicU64::new(0),
            recv_dedups: AtomicU64::new(0),
            recv_tx,
            recv_rx: Mutex::new(recv_rx),
            write_mu: Mutex::new(()),
            replay: StdMutex::new(VecDeque::new()),
            monitor: StdMutex::new(None),
        });

        let handle = tokio::spawn(monitor_loop(inner.clone()));
        *inner.monitor.lock().unwrap() = Some(handle);

        Group { inner }
    }

    /// The group's unique identifier.
    pub fn group_id(&self) -> u32 {
        self.inner.group_id
    }

    /// The group's redundancy mode.
    pub fn mode(&self) -> GroupMode {
        self.inner.mode
    }

    /// Sets the minimum backup link stability timeout, with a 60 ms lower bound.
    /// The effective threshold also depends on RTT and negotiated latency.
    /// Has no effect in broadcast mode.
    pub fn set_stability_timeout(&self, d: Duration) {
        self.inner.stab_timeout.store(
            d.max(MIN_GROUP_STAB_TIMEOUT).as_micros() as u64,
            Ordering::Release,
        );
    }

    /// Dials `addr` as a new member of the group (forcing the group's shared ISN
    /// and advertising the group handshake extension), then registers it.
    /// `token` is a caller-chosen identifier; `weight` sets backup-mode
    /// activation priority (higher preferred).
    pub async fn connect(
        &self,
        addr: &str,
        cfg: &Config,
        token: i32,
        weight: u16,
    ) -> Result<(), Error> {
        if self.inner.closing.load(Ordering::Acquire) {
            return Err(Error::GroupClosed);
        }
        // Seed the backup stability timeout from this dial's config (clamped at
        // the libsrt 60ms floor), so a configured group_stab_timeout takes effect.
        self.inner.stab_timeout.store(
            cfg.group_stab_timeout
                .max(MIN_GROUP_STAB_TIMEOUT)
                .as_micros() as u64,
            Ordering::Release,
        );
        let remote: SocketAddr = addr
            .parse()
            .map_err(|_| Error::NilConnection)
            .or_else(|_| resolve(addr))?;
        let socket = super::bind_udp(local_bind_for(&remote), cfg)
            .map_err(|_| Error::NilConnection)?;
        let group = GroupDialParams {
            isn: self.inner.group_isn,
            group_id: self.inner.group_id,
            group_type: self.inner.mode.wire_type(),
            group_weight: weight,
        };
        let conn = dial_grouped(socket, remote, cfg, group)
            .await
            .map_err(|_| Error::NilConnection)?;
        self.add_conn(conn, token, weight).await
    }

    /// Registers an already-connected [`Conn`] as a group member and starts its
    /// receive task. `token` is a caller-chosen identifier returned in
    /// [`Group::members`]; `weight` sets backup-mode activation priority.
    pub async fn add_conn(
        &self,
        conn: Conn,
        token: i32,
        weight: u16,
    ) -> Result<(), Error> {
        if self.inner.closing.load(Ordering::Acquire) {
            return Err(Error::GroupClosed);
        }
        let conn = Arc::new(conn);

        // Read the negotiated group fields once (peer_group_id gates whether the
        // group may share this link's sequence space; peer_isn seeds dedup).
        let info = conn.group_info().await;
        let peer_group_id = info.map(|i| i.peer_group_id).unwrap_or(0);
        let peer_isn = info.map(|i| i.peer_isn);
        let peer_addr = conn.peer_addr();

        // Seed the receive-dedup baseline from the first member's peer ISN
        // (libsrt `m_RcvBaseSeqNo = decseq(m_iPeerISN)`), if not already set.
        if let Some(isn) = peer_isn {
            let _ = self.inner.rcv_base_seq.compare_exchange(
                -1,
                isn.dec().value() as i64,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }

        // Align a mid-stream-added, group-aware member to the group's current send
        // sequence so it contributes to the shared sequence space immediately
        // rather than resuming at its own ISN and being deduped until it catches
        // up (libsrt overrides a joining socket's send seq to m_iLastSchedSeqNo).
        // The first member adopts its own ISN as the group sequence (seeded by the
        // send paths); only later members are overridden.
        if peer_group_id != 0 {
            let last = self.inner.last_sched_seq.load(Ordering::Acquire);
            if last >= 0 {
                conn.override_snd_seq(Number::new(last as u32)).await;
            }
        }

        let now = Instant::now();
        let mut mc = MemberConn {
            conn: conn.clone(),
            token,
            weight,
            status: MemberStatus::Idle,
            backup: BackupState::Standby,
            peer_group_id,
            peer_addr,
            pending_since: now,
            last_response: now,
            active_since: None,
            unstable_since: None,
            wary_since: None,
            prev_drops: 0,
            broken_at: None,
            recv_task: None,
        };
        mc.recv_task = Some(spawn_recv_task(self.inner.clone(), conn));

        self.inner.members.lock().unwrap().push(mc);
        Ok(())
    }

    /// Registers a connection whose handshake is still in progress. The monitor
    /// promotes it to [`MemberStatus::Idle`] (starting its receive task) once
    /// connected, or marks it broken after five seconds.
    pub async fn add_pending_conn(
        &self,
        conn: Conn,
        token: i32,
        weight: u16,
    ) -> Result<(), Error> {
        if self.inner.closing.load(Ordering::Acquire) {
            return Err(Error::GroupClosed);
        }
        let conn = Arc::new(conn);
        let peer_addr = conn.peer_addr();
        let now = Instant::now();
        let mc = MemberConn {
            conn,
            token,
            weight,
            status: MemberStatus::Pending,
            backup: BackupState::Standby,
            peer_group_id: 0,
            peer_addr,
            pending_since: now,
            last_response: now,
            active_since: None,
            unstable_since: None,
            wary_since: None,
            prev_drops: 0,
            broken_at: None,
            recv_task: None,
        };
        self.inner.members.lock().unwrap().push(mc);
        Ok(())
    }

    /// Sends `data` across the group per its mode. Returns the bytes accepted, or
    /// an error if no member could send.
    pub async fn write(&self, data: &[u8]) -> Result<usize, Error> {
        if self.inner.closing.load(Ordering::Acquire) {
            return Err(Error::GroupClosed);
        }
        let _w = self.inner.write_mu.lock().await;
        match self.inner.mode {
            GroupMode::Broadcast => self.write_broadcast(data).await,
            GroupMode::Backup => self.write_backup(data).await,
        }
    }

    /// Broadcast send: write on every Running and Idle member; at least one must
    /// succeed. Members that error are marked broken; an Idle member that
    /// succeeds is promoted to Running. Deduplication on the receive side keeps
    /// the shared sequence space (coordinated at dial) consistent.
    async fn write_broadcast(&self, data: &[u8]) -> Result<usize, Error> {
        // Snapshot the deliverable members under the lock, then release it before
        // any `.await` (the `!Send` guard enforces this at compile time).
        let targets: Vec<Arc<Conn>> = {
            let members = self.inner.members.lock().unwrap();
            members
                .iter()
                .filter(|m| {
                    matches!(m.status, MemberStatus::Running | MemberStatus::Idle)
                })
                .map(|m| m.conn.clone())
                .collect()
        };
        if targets.is_empty() {
            return Err(Error::AllMembersFailed);
        }

        let mut written = 0usize;
        let mut any_ok = false;
        let mut broken: Vec<Arc<Conn>> = Vec::new();
        let mut promoted: Vec<Arc<Conn>> = Vec::new();
        let mut leader: Option<Arc<Conn>> = None;
        for conn in &targets {
            // Plain write stamps the member's own source time (srctime
            // coordination is deferred — surto members have independent clock
            // epochs) and honors the live in-order default. Correct for dedup.
            match conn.write(data).await {
                Ok(n) => {
                    written = n;
                    any_ok = true;
                    self.inner.sent_packets.fetch_add(1, Ordering::Relaxed);
                    promoted.push(conn.clone());
                    if leader.is_none() {
                        leader = Some(conn.clone());
                    }
                }
                Err(_) => broken.push(conn.clone()),
            }
        }

        // Record the group's next scheduling sequence from the leader, so a
        // member added mid-stream can be aligned to the live sequence space
        // (otherwise it would resume at its own ISN and be deduped until it
        // catches up — or lose data if the primary then dies). libsrt
        // m_iLastSchedSeqNo = nextseq (group.cpp:1469-1473).
        if let Some(conn) = &leader
            && let Some(next) = conn.sched_seq_no().await
        {
            self.inner
                .last_sched_seq
                .store(next.value() as i64, Ordering::Release);
        }

        // Re-acquire to apply status transitions, matching members by Arc identity.
        {
            let mut members = self.inner.members.lock().unwrap();
            for m in members.iter_mut() {
                if broken.iter().any(|c| Arc::ptr_eq(c, &m.conn)) {
                    mark_broken(m, self.inner.mode);
                } else if m.status == MemberStatus::Idle
                    && promoted.iter().any(|c| Arc::ptr_eq(c, &m.conn))
                {
                    m.status = MemberStatus::Running;
                }
            }
        }

        if any_ok {
            Ok(written)
        } else {
            Err(Error::AllMembersFailed)
        }
    }

    /// Sends through active links, retaining messages for replay on failover.
    /// Activates a standby when needed and silences redundant links once stable.
    async fn write_backup(&self, data: &[u8]) -> Result<usize, Error> {
        let now = Instant::now();

        // Phase 1: classify members under the lock (active vs standby) and the
        // max weight in each class. Released before any `.await`.
        struct Target {
            conn: Arc<Conn>,
            weight: u16,
        }
        let (active, standby, max_active_w, max_standby_w) = {
            let members = self.inner.members.lock().unwrap();
            let mut active = Vec::new();
            let mut standby = Vec::new();
            let mut maw = 0u16;
            let mut msw = 0u16;
            for m in members.iter() {
                match m.status {
                    MemberStatus::Broken | MemberStatus::Pending => {}
                    MemberStatus::Running if m.backup.is_active() => {
                        maw = maw.max(m.weight);
                        active.push(Target {
                            conn: m.conn.clone(),
                            weight: m.weight,
                        });
                    }
                    MemberStatus::Idle => {
                        msw = msw.max(m.weight);
                        standby.push(Target {
                            conn: m.conn.clone(),
                            weight: m.weight,
                        });
                    }
                    MemberStatus::Running => {
                        // Running + Standby backup state = a silenced standby.
                        msw = msw.max(m.weight);
                        standby.push(Target {
                            conn: m.conn.clone(),
                            weight: m.weight,
                        });
                    }
                }
            }
            (active, standby, maw, msw)
        };

        // Snapshot the active link's send rate to transfer onto a standby.
        let active_rate = match active.first() {
            Some(t) => t.conn.rate_estimate().await,
            None => 0,
        };

        // Send on all currently active members.
        let mut written = 0usize;
        let mut nsucc = 0usize;
        let mut broken: Vec<Arc<Conn>> = Vec::new();
        let mut first_sender: Option<Arc<Conn>> = None;
        for t in &active {
            match t.conn.write(data).await {
                Ok(n) => {
                    written = n;
                    nsucc += 1;
                    self.inner.sent_packets.fetch_add(1, Ordering::Relaxed);
                    if first_sender.is_none() {
                        first_sender = Some(t.conn.clone());
                    }
                }
                Err(_) => broken.push(t.conn.clone()),
            }
        }
        self.apply_broken(&broken);

        // Buffer the message for failover replay (keyed by the sender's seq) and
        // record the group's next scheduling sequence.
        let mut buffered = false;
        if let Some(conn) = &first_sender {
            let next = conn.sched_seq_no().await.unwrap_or(Number::new(0));
            self.inner
                .last_sched_seq
                .store(next.value() as i64, Ordering::Release);
            self.buffer_msg(next.dec(), data).await;
            buffered = true;
        }

        let need_activation = nsucc == 0 || max_active_w < max_standby_w;
        if need_activation && !standby.is_empty() {
            let mut standby = standby;
            standby.sort_by_key(|t| std::cmp::Reverse(t.weight)); // weight desc
            for t in &standby {
                if active_rate > 0 {
                    t.conn.set_rate_estimate(active_rate).await;
                }
                // Always align the activated link to the group's sequence space
                // and replay the buffer (libsrt sendBackupRexmit runs whenever a
                // standby is activated, NOT only on a full break). When an active
                // link already sent this message it is in the buffer, so the
                // replay re-stamps it at the right sequence — DON'T also bare-write
                // it (that would double-send on this link at two sequences). Only
                // when the message was not buffered (full failover, nothing active
                // sent) do we send it directly after the replay.
                let replay_ok = self.replay_sender_buf(&t.conn).await;
                let send_ok = if buffered {
                    replay_ok
                } else {
                    match t.conn.write(data).await {
                        Ok(n) => {
                            written = n;
                            true
                        }
                        Err(_) => false,
                    }
                };
                if send_ok {
                    nsucc += 1;
                    self.inner.sent_packets.fetch_add(1, Ordering::Relaxed);
                    self.promote_active(&t.conn, now);
                    // Align the receiver on activation so it does not request retransmission
                    // of packets missed while idle. This matters for bidirectional links.
                    let base = self.inner.rcv_base_seq.load(Ordering::Acquire);
                    if base >= 0 {
                        t.conn
                            .reset_recv_state(Number::new(base as u32).inc())
                            .await;
                    }
                    if !buffered {
                        let next = t.conn.sched_seq_no().await.unwrap_or(Number::new(0));
                        self.inner
                            .last_sched_seq
                            .store(next.value() as i64, Ordering::Release);
                        self.buffer_msg(next.dec(), data).await;
                    }
                    break; // one standby activated per write
                } else {
                    self.apply_broken(std::slice::from_ref(&t.conn));
                }
            }
        }

        // Silence redundant links so only the best link keeps sending.
        self.silence_redundant_links();

        if nsucc > 0 {
            Ok(written)
        } else {
            Err(Error::AllMembersFailed)
        }
    }

    /// Marks the given member conns broken (re-acquires the member lock briefly).
    fn apply_broken(&self, conns: &[Arc<Conn>]) {
        if conns.is_empty() {
            return;
        }
        let mut members = self.inner.members.lock().unwrap();
        for m in members.iter_mut() {
            if conns.iter().any(|c| Arc::ptr_eq(c, &m.conn)) {
                mark_broken(m, self.inner.mode);
            }
        }
    }

    /// Promotes a member to Running/ActiveFresh.
    fn promote_active(&self, conn: &Arc<Conn>, now: Instant) {
        let mut members = self.inner.members.lock().unwrap();
        if let Some(m) = members.iter_mut().find(|m| Arc::ptr_eq(&m.conn, conn)) {
            m.status = MemberStatus::Running;
            assign_backup_state(m, BackupState::ActiveFresh, now);
            m.last_response = now;
        }
    }

    /// Appends a message for replay and removes messages acknowledged by at least
    /// one sender, then enforces the buffer limit.
    async fn buffer_msg(&self, seq: Number, data: &[u8]) {
        // Compute the max sender-acked boundary across non-broken members.
        let conns: Vec<Arc<Conn>> = {
            let members = self.inner.members.lock().unwrap();
            members
                .iter()
                .filter(|m| m.status != MemberStatus::Broken)
                .map(|m| m.conn.clone())
                .collect()
        };
        let mut max_acked: Option<Number> = None;
        for c in &conns {
            if let Some(a) = c.send_acked_seq().await {
                max_acked = Some(match max_acked {
                    Some(m) if m.greater_than_or_equal(a) => m,
                    _ => a,
                });
            }
        }

        let mut buf = self.inner.replay.lock().unwrap();
        // Prune ACK-confirmed messages (seq strictly before the acked boundary).
        if let Some(acked) = max_acked {
            while let Some(front) = buf.front() {
                if front.seq_no.less_than(acked) {
                    buf.pop_front();
                } else {
                    break;
                }
            }
        }
        buf.push_back(BufferedMsg {
            seq_no: seq,
            src_time: 0, // srctime coordination deferred (see module docs)
            data: data.to_vec(),
        });
        while buf.len() > DEFAULT_SENDER_BUF_CAP {
            buf.pop_front();
        }
    }

    /// Replays all buffered messages onto a freshly activated link, preserving
    /// order so the receiver resumes seamlessly (duplicates are deduped).
    /// Aligns a freshly activated link to the group's sequence space and replays
    /// the buffered messages onto it (the receiver deduplicates the ones it
    /// already delivered). Returns `true` if the link accepted everything (so the
    /// caller can treat the activation as successful). Mirrors libsrt
    /// `sendBackupRexmit` including its `skip_initial` branch.
    async fn replay_sender_buf(&self, conn: &Arc<Conn>) -> bool {
        // Sequence overrides require a group-aware peer that deduplicates replayed
        // packets.
        let group_aware = {
            let members = self.inner.members.lock().unwrap();
            members
                .iter()
                .find(|m| Arc::ptr_eq(&m.conn, conn))
                .map(|m| m.peer_group_id != 0)
                .unwrap_or(false)
        };
        let (first_seq, msgs): (Option<Number>, Vec<Vec<u8>>) = {
            let buf = self.inner.replay.lock().unwrap();
            (
                buf.front().map(|m| m.seq_no),
                buf.iter().map(|m| m.data.clone()).collect(),
            )
        };

        // Empty buffer: nothing to replay, but still jump to the group's current
        // scheduling sequence so the link does not resume at its idle ISN and
        // collide with already-delivered sequence numbers on a group receiver.
        if msgs.is_empty() {
            if group_aware {
                let last = self.inner.last_sched_seq.load(Ordering::Acquire);
                if last >= 0 {
                    conn.override_snd_seq(Number::new(last as u32)).await;
                }
            }
            return true;
        }

        // Align to the buffer's first message so replayed packets carry their
        // original sequence numbers. If the override is rejected because the
        // link's own next_seq is already AHEAD of the buffer front (a silenced
        // link with in-flight data), skip the already-sent prefix and replay only
        // the suffix from the link's current position (libsrt `skip_initial`).
        let mut skip = 0usize;
        if group_aware
            && let Some(seq) = first_seq
            && !conn.override_snd_seq(seq).await
            && let Some(cur) = conn.sched_seq_no().await
        {
            skip = seq.distance(cur).max(0) as usize;
        }
        let mut ok = true;
        for data in msgs.into_iter().skip(skip) {
            if conn.write(&data).await.is_err() {
                ok = false;
            }
        }
        ok
    }

    /// Keeps the highest-weight stable link active and demotes redundant links.
    /// Keepalive-on-silence is not implemented.
    fn silence_redundant_links(&self) {
        let now = Instant::now();
        let mut members = self.inner.members.lock().unwrap();
        // Find the highest-weight stable member.
        let mut stable_count = 0usize;
        let mut max_weight_stable = 0u16;
        let mut stable_idx: Option<usize> = None;
        for (i, m) in members.iter().enumerate() {
            if m.status == MemberStatus::Running
                && m.backup.is_active()
                && m.backup == BackupState::ActiveStable
            {
                stable_count += 1;
                if stable_count == 1 || m.weight > max_weight_stable {
                    max_weight_stable = m.weight;
                    stable_idx = Some(i);
                }
            }
        }
        if stable_count == 0 {
            return; // keep data flowing — only silence when a stable link exists
        }
        for i in 0..members.len() {
            let m = &members[i];
            if m.status != MemberStatus::Running || !m.backup.is_active() {
                continue;
            }
            if Some(i) == stable_idx {
                continue; // keep the best stable link
            }
            let should_silence =
                m.backup == BackupState::ActiveStable || m.weight <= max_weight_stable;
            if should_silence {
                assign_backup_state(&mut members[i], BackupState::Standby, now);
            }
        }
    }

    /// Receives the next deduplicated payload, or `None` once the group is closed
    /// and all members are broken.
    pub async fn read(&self) -> Option<Vec<u8>> {
        let mut rx = self.inner.recv_rx.lock().await;
        loop {
            // Closing aborts receive tasks, so a pending reader needs an explicit
            // wakeup rather than relying on a Broken message.
            if self.inner.closing.load(Ordering::Acquire) {
                return None;
            }
            let item = tokio::select! {
                biased;
                _ = self.inner.closed_notify.notified() => return None,
                it = rx.recv() => it?,
            };
            match item {
                RecvItem::Broken => {
                    if self.all_broken() {
                        return None;
                    }
                    continue;
                }
                RecvItem::Data { pkt_seq, data } => {
                    let base = self.inner.rcv_base_seq.load(Ordering::Acquire);
                    if base >= 0 {
                        let b = Number::new(base as u32);
                        // Compare sequence numbers with wrapping arithmetic to drop duplicates.
                        if Number::new(pkt_seq).less_than_or_equal(b) {
                            self.inner.recv_dedups.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }
                    self.inner
                        .rcv_base_seq
                        .store(pkt_seq as i64, Ordering::Release);
                    self.inner.recv_packets.fetch_add(1, Ordering::Relaxed);
                    return Some(data);
                }
            }
        }
    }

    /// Whether every member is broken (or there are none).
    fn all_broken(&self) -> bool {
        let members = self.inner.members.lock().unwrap();
        if members.is_empty() {
            return true;
        }
        members.iter().all(|m| m.status == MemberStatus::Broken)
    }

    /// A snapshot of every member's state.
    pub fn members(&self) -> Vec<GroupMemberData> {
        self.inner
            .members
            .lock()
            .unwrap()
            .iter()
            .map(MemberConn::member_data)
            .collect()
    }

    /// Aggregate group statistics.
    pub fn stats(&self) -> GroupStats {
        let (members, active_members) = {
            let m = self.inner.members.lock().unwrap();
            (
                m.len(),
                m.iter()
                    .filter(|x| x.status == MemberStatus::Running)
                    .count(),
            )
        };
        GroupStats {
            members,
            active_members,
            sent_packets: self.inner.sent_packets.load(Ordering::Relaxed),
            recv_packets: self.inner.recv_packets.load(Ordering::Relaxed),
            recv_dedups: self.inner.recv_dedups.load(Ordering::Relaxed),
        }
    }

    /// Returns the minimum measured RTT across running members, or `None` when
    /// no measurement is available.
    pub async fn rtt(&self) -> Option<Duration> {
        let conns: Vec<Arc<Conn>> = {
            let members = self.inner.members.lock().unwrap();
            members
                .iter()
                .filter(|m| m.status == MemberStatus::Running)
                .map(|m| m.conn.clone())
                .collect()
        };
        let mut min: Option<i64> = None;
        for c in &conns {
            if let Some(s) = c.stats().await
                && s.rtt_us > 0
            {
                min = Some(match min {
                    Some(m) if m <= s.rtt_us => m,
                    _ => s.rtt_us,
                });
            }
        }
        min.map(|us| Duration::from_micros(us as u64))
    }

    /// Closes all member connections and stops the group's background tasks.
    pub async fn close(&self) {
        if self.inner.closing.swap(true, Ordering::AcqRel) {
            return; // already closing
        }
        self.inner.closed_notify.notify_waiters();

        // Snapshot the member conns + their recv tasks, then release the lock.
        let (conns, mut tasks): (Vec<Arc<Conn>>, Vec<JoinHandle<()>>) = {
            let mut members = self.inner.members.lock().unwrap();
            let mut conns = Vec::new();
            let mut tasks = Vec::new();
            for m in members.iter_mut() {
                conns.push(m.conn.clone());
                if let Some(t) = m.recv_task.take() {
                    tasks.push(t);
                }
            }
            (conns, tasks)
        };
        if let Some(t) = self.inner.monitor.lock().unwrap().take() {
            tasks.push(t);
        }

        for conn in &conns {
            conn.close().await;
        }
        for t in tasks {
            t.abort();
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        // Best-effort teardown for a dropped (not explicitly closed) group: stop
        // the background tasks so they don't outlive the handle.
        self.inner.closing.store(true, Ordering::Release);
        self.inner.closed_notify.notify_waiters();
        if let Some(t) = self.inner.monitor.lock().unwrap().take() {
            t.abort();
        }
        let mut members = self.inner.members.lock().unwrap();
        for m in members.iter_mut() {
            if let Some(t) = m.recv_task.take() {
                t.abort();
            }
        }
    }
}

/// Marks a member broken and records its removal deadline.
fn mark_broken(m: &mut MemberConn, mode: GroupMode) {
    m.status = MemberStatus::Broken;
    if mode == GroupMode::Backup {
        m.backup = BackupState::Broken;
    }
    if m.broken_at.is_none() {
        m.broken_at = Some(Instant::now());
    }
}

/// Microseconds elapsed from `earlier` to `now` (saturating, never negative).
fn dur_us(now: Instant, earlier: Instant) -> i64 {
    now.saturating_duration_since(earlier).as_micros() as i64
}

/// Applies a backup state transition and updates its timing fields.
fn assign_backup_state(m: &mut MemberConn, state: BackupState, now: Instant) {
    m.backup = state;
    match state {
        BackupState::Standby | BackupState::Broken => {
            m.active_since = None;
            m.unstable_since = None;
            m.wary_since = None;
        }
        BackupState::ActiveFresh => {
            if m.active_since.is_none() {
                m.active_since = Some(now);
            }
            m.unstable_since = None;
            m.wary_since = None;
        }
        BackupState::ActiveStable => {
            m.active_since = None;
            m.unstable_since = None;
            m.wary_since = None;
        }
        BackupState::ActiveUnstable => {
            if m.unstable_since.is_none() {
                m.unstable_since = Some(now);
            }
            m.active_since = None;
            m.wary_since = None;
        }
        BackupState::ActiveWary => {
            if m.wary_since.is_none() {
                m.wary_since = Some(now);
            }
        }
    }
}

/// Classifies link stability from response timing, RTT, drops, and negotiated
/// latency. The caller supplies a snapshot so this calculation is deterministic.
#[allow(clippy::too_many_arguments)]
fn qualify_backup_state(
    cur: BackupState,
    active_since: Option<Instant>,
    unstable_since: Option<Instant>,
    wary_since: Option<Instant>,
    us_since_last_recv: i64,
    new_drops: bool,
    rtt_us: i64,
    rtt_var_us: i64,
    peer_latency_us: i64,
    min_stab_us: i64,
    now: Instant,
) -> BackupState {
    if cur == BackupState::Standby {
        return BackupState::Standby;
    }
    let initial_us = min_stab_us.max(peer_latency_us);
    let probing_us = initial_us + 50_000; // +50ms (5 × COMM_SYN_INTERVAL_US)
    let is_activation = active_since
        .map(|t| dur_us(now, t) <= probing_us)
        .unwrap_or(false);
    let stability_us = if is_activation {
        initial_us
    } else {
        // min(max(min_stab, 2·SRTT + 4·RTTVar), peer_latency); floor the cap at
        // min_stab so a degenerate latency=0 (file-mode backup) does not yield a
        // zero timeout (libsrt backup is a live/TSBPD concept where latency > 0).
        let dynamic = 2 * rtt_us + 4 * rtt_var_us;
        let cap = peer_latency_us.max(min_stab_us);
        dynamic.max(min_stab_us).min(cap)
    };
    // Responsiveness = the more recent of (time since activation, time since the
    // last inbound packet of any kind). libsrt `last_rsp = max(freshActivationStart,
    // lastRspTime())`; in elapsed terms that is the min of the two ages. Using the
    // conn's true last-inbound time (not just received DATA) keeps a one-way live
    // sender stable — its keepalives/ACKs prove the link is alive.
    let us_since_active = active_since.map(|t| dur_us(now, t)).unwrap_or(i64::MAX);
    let since_response_us = us_since_active.min(us_since_last_recv);
    if since_response_us > stability_us {
        return BackupState::ActiveUnstable;
    }
    if new_drops && !is_activation {
        return BackupState::ActiveUnstable;
    }
    if is_activation {
        return BackupState::ActiveFresh;
    }
    let is_wary = wary_since.is_some();
    let is_wary_probing = wary_since
        .map(|t| dur_us(now, t) <= 4 * peer_latency_us)
        .unwrap_or(false);
    let is_unstable = unstable_since.is_some();
    if is_unstable && !is_wary {
        return BackupState::ActiveWary;
    }
    if is_wary_probing {
        return BackupState::ActiveWary;
    }
    BackupState::ActiveStable
}

/// Activates the highest-weight standby, returning whether one was available.
/// The caller holds the member lock.
fn activate_best_standby(members: &mut [MemberConn], now: Instant) -> bool {
    let mut best: Option<usize> = None;
    for (i, m) in members.iter().enumerate() {
        let is_standby = m.status == MemberStatus::Idle
            || (m.status == MemberStatus::Running && m.backup == BackupState::Standby);
        if m.status != MemberStatus::Broken && is_standby {
            match best {
                Some(b) if members[b].weight >= m.weight => {}
                _ => best = Some(i),
            }
        }
    }
    if let Some(i) = best {
        members[i].status = MemberStatus::Running;
        assign_backup_state(&mut members[i], BackupState::ActiveFresh, now);
        members[i].active_since = Some(now);
        members[i].last_response = now;
        true
    } else {
        false
    }
}

/// Fans a member's received packets into the group channel and signals when
/// the member closes.
fn spawn_recv_task(inner: Arc<GroupInner>, conn: Arc<Conn>) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            if inner.closing.load(Ordering::Acquire) {
                return;
            }
            match conn.read_msg_ctrl().await {
                Some((data, ctrl)) => {
                    {
                        let mut members = inner.members.lock().unwrap();
                        if let Some(m) =
                            members.iter_mut().find(|m| Arc::ptr_eq(&m.conn, &conn))
                        {
                            m.last_response = Instant::now();
                            if m.status == MemberStatus::Idle {
                                m.status = MemberStatus::Running;
                            }
                        }
                    }
                    if inner
                        .recv_tx
                        .send(RecvItem::Data {
                            pkt_seq: ctrl.pkt_seq,
                            data,
                        })
                        .await
                        .is_err()
                    {
                        return; // group dropped the receiver
                    }
                }
                None => {
                    // Mark the member broken before waking readers so all_broken() sees
                    // the terminal state.
                    {
                        let mut members = inner.members.lock().unwrap();
                        if let Some(m) =
                            members.iter_mut().find(|m| Arc::ptr_eq(&m.conn, &conn))
                        {
                            mark_broken(m, inner.mode);
                        }
                    }
                    let _ = inner.recv_tx.send(RecvItem::Broken).await;
                    return;
                }
            }
        }
    })
}

/// Monitors pending and broken members and updates backup stability.
/// Exits when the group closes.
async fn monitor_loop(inner: Arc<GroupInner>) {
    let mut tick = tokio::time::interval(MONITOR_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        if inner.closing.load(Ordering::Acquire) {
            return;
        }
        check_members(&inner).await;
    }
}

/// One monitor pass. Uses the snapshot/drop/await/re-acquire discipline so the
/// member-table guard never crosses an `.await` (libsrt lock-order rule).
async fn check_members(inner: &Arc<GroupInner>) {
    // Snapshot the pending members' conns under the lock, then release it.
    let pending: Vec<(Arc<Conn>, bool)> = {
        let members = inner.members.lock().unwrap();
        members
            .iter()
            .filter(|m| m.status == MemberStatus::Pending)
            .map(|m| (m.conn.clone(), m.pending_since.elapsed() > PENDING_TIMEOUT))
            .collect()
    };

    // Probe each pending member's connection state outside the lock.
    let mut promote: Vec<Arc<Conn>> = Vec::new();
    let mut timeout: Vec<Arc<Conn>> = Vec::new();
    for (conn, expired) in pending {
        if conn.state().await == crate::conn::ConnState::Connected {
            promote.push(conn);
        } else if expired {
            timeout.push(conn);
        }
    }

    // Re-acquire to apply transitions and remove long-broken members.
    let mut to_start: Vec<Arc<Conn>> = Vec::new();
    {
        let mut members = inner.members.lock().unwrap();
        let now = Instant::now();
        for m in members.iter_mut() {
            if m.status == MemberStatus::Pending {
                if promote.iter().any(|c| Arc::ptr_eq(c, &m.conn)) {
                    m.status = MemberStatus::Idle;
                    m.last_response = now;
                    to_start.push(m.conn.clone());
                } else if timeout.iter().any(|c| Arc::ptr_eq(c, &m.conn)) {
                    mark_broken(m, inner.mode);
                }
            }
        }
        members.retain_mut(|m| {
            let drop_it = m.status == MemberStatus::Broken
                && m.broken_at
                    .map(|t| t.elapsed() > BROKEN_RETENTION)
                    .unwrap_or(false);
            if drop_it && let Some(t) = m.recv_task.take() {
                t.abort();
            }
            !drop_it
        });
    }

    // Start receive tasks for newly promoted members (outside the lock).
    for conn in to_start {
        let task = spawn_recv_task(inner.clone(), conn.clone());
        let mut members = inner.members.lock().unwrap();
        if let Some(m) = members.iter_mut().find(|m| Arc::ptr_eq(&m.conn, &conn)) {
            m.recv_task = Some(task);
        } else {
            task.abort();
        }
    }

    if inner.mode == GroupMode::Backup {
        qualify_backup_members(inner).await;
    }
}

/// The backup-mode monitor pass: qualifies each running member's stability from
/// its stats, applies the state transitions, breaks links that stay unstable too
/// long (only when a stable alternative exists — C5), and activates a standby
/// when no active link remains. Uses snapshot/drop/await/re-acquire so the member
/// guard never crosses an `.await`.
async fn qualify_backup_members(inner: &Arc<GroupInner>) {
    struct Snap {
        conn: Arc<Conn>,
        backup: BackupState,
        active_since: Option<Instant>,
        unstable_since: Option<Instant>,
        wary_since: Option<Instant>,
        prev_drops: u64,
    }
    let snaps: Vec<Snap> = {
        let members = inner.members.lock().unwrap();
        members
            .iter()
            .filter(|m| m.status == MemberStatus::Running)
            .map(|m| Snap {
                conn: m.conn.clone(),
                backup: m.backup,
                active_since: m.active_since,
                unstable_since: m.unstable_since,
                wary_since: m.wary_since,
                prev_drops: m.prev_drops,
            })
            .collect()
    };

    // Qualify each running member from its stats (fetched outside the lock). The
    // responsiveness signal is the conn's true last-inbound time (us_since_last_recv),
    // not application data — keepalives/ACKs keep a one-way sender's link alive.
    let now = Instant::now();
    let min_stab_us = inner.stab_timeout.load(Ordering::Acquire) as i64;
    let mut results: Vec<(Arc<Conn>, BackupState, u64)> = Vec::new();
    for s in &snaps {
        let (rtt_us, rtt_var_us, latency_us, sent_dropped, us_since_recv) =
            match s.conn.stats().await {
                Some(st) => (
                    st.rtt_us,
                    st.rtt_var_us,
                    st.negotiated_latency_us,
                    st.sent_dropped,
                    st.us_since_last_recv,
                ),
                // No stats: the conn is gone — treat as maximally unresponsive.
                None => (0, 0, 0, s.prev_drops, i64::MAX),
            };
        let new_drops = sent_dropped > s.prev_drops;
        let new_state = qualify_backup_state(
            s.backup,
            s.active_since,
            s.unstable_since,
            s.wary_since,
            us_since_recv,
            new_drops,
            rtt_us,
            rtt_var_us,
            latency_us,
            min_stab_us,
            now,
        );
        results.push((s.conn.clone(), new_state, sent_dropped));
    }

    // Apply transitions, break stuck-unstable links, and re-activate if needed.
    // Serialize the apply (especially standby activation) against write_backup by
    // holding write_mu, so the monitor and a concurrent write cannot both activate
    // a standby (libsrt holds one group lock across the whole pipeline). The stats
    // probing above already ran outside this lock, so it is not stalled. The
    // critical section below is await-free, so write_mu is held only briefly.
    let _w = inner.write_mu.lock().await;
    let mut members = inner.members.lock().unwrap();
    for (conn, new_state, sent_dropped) in &results {
        if let Some(m) = members
            .iter_mut()
            .find(|m| Arc::ptr_eq(&m.conn, conn) && m.status == MemberStatus::Running)
        {
            m.prev_drops = *sent_dropped;
            assign_backup_state(m, *new_state, now);
        }
    }
    let num_stable = members
        .iter()
        .filter(|m| {
            m.status == MemberStatus::Running && m.backup == BackupState::ActiveStable
        })
        .count();
    // Break members unstable beyond the peer-idle timeout — but only when a stable
    // alternative exists, so the only active link is never broken (C5; libsrt
    // sendBackup_CheckUnstableSockets num_stable>0 guard).
    if num_stable > 0 {
        for m in members.iter_mut() {
            if m.status == MemberStatus::Running
                && m.backup == BackupState::ActiveUnstable
                && m.unstable_since
                    .map(|t| now.saturating_duration_since(t) > DEFAULT_PEER_IDLE_TIMEOUT)
                    .unwrap_or(false)
            {
                mark_broken(m, GroupMode::Backup);
            }
        }
    }
    let has_active = members
        .iter()
        .any(|m| m.status == MemberStatus::Running && m.backup.is_active());
    if !has_active {
        activate_best_standby(&mut members, now);
    }
}

/// Resolves a `host:port` string to a socket address (first resolved address).
fn resolve(addr: &str) -> Result<SocketAddr, Error> {
    use std::net::ToSocketAddrs;
    addr.to_socket_addrs()
        .ok()
        .and_then(|mut it| it.next())
        .ok_or(Error::NilConnection)
}

/// The local bind address for dialing `remote` (an unspecified address of the
/// matching family, ephemeral port).
fn local_bind_for(remote: &SocketAddr) -> SocketAddr {
    match remote {
        SocketAddr::V4(_) => SocketAddr::from(([0, 0, 0, 0], 0)),
        SocketAddr::V6(_) => SocketAddr::from(([0u16; 8], 0)),
    }
}
