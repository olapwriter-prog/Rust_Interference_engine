//! Expert streaming for mixture-of-experts models larger than RAM, after TokenWing
//! (<https://github.com/runmyai/tokenwing>, MIT).
//!
//! The routed experts stay on the SSD. Each MoE layer gets a pool of RAM slots, one expert
//! (its gate, up and down rows) per slot, filled by unbuffered reads that skip the OS file
//! cache (`O_DIRECT`, `FILE_FLAG_NO_BUFFERING`, `F_NOCACHE`), so the cache never holds a
//! second copy. Everything else of the model (attention, shared experts, routers, norms,
//! embeddings) keeps being read through the memory map.
//!
//! * **Demand reads** fetch the experts a layer's router selected that are not resident;
//!   I/O threads serve them before any prefetch.
//! * **Prefetch**: the routers of the next layers, applied to the current layer's input
//!   plus its shared-expert output, predict their experts (TokenWing's predictor); those
//!   are read while the current layer computes. A prediction gets a slot only when an
//!   I/O thread starts it, and predictions for a layer are dropped once it runs.
//! * **Eviction**: each slot's value is its use count, halved every 64 tokens; the lowest
//!   value leaves first, ties to the least recently used. A prefetched expert not used yet
//!   is worth 0 but is not evicted by another prefetch of the same token.
//! * **Elastic RAM**: slot buffers are allocated as the cache fills, and given back when
//!   free RAM drops below the headroom.
//!
//! Standard GGUF files work as they are: a read requests the 4 KiB-aligned span around an
//! expert's bytes. Streaming never changes results: every selected expert is computed
//! with its full weights, in the same order as without streaming.

use crate::model::{Ffn, Model};
use crate::quant::GgmlType;
use crate::sysio::{aligned_span, mem_info, AlignedBuf, DirectFile, IO_ALIGN};
use crate::tensor::Weight;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Settings of [`ExpertStreamer`].
#[derive(Clone, Debug)]
pub struct StreamConfig {
    /// RAM for the expert cache. `None`: free RAM minus `headroom` minus the memory the
    /// rest of the model is expected to use.
    pub cache_bytes: Option<u64>,
    /// RAM left for other programs.
    pub headroom: u64,
    /// Threads reading from the SSD (each with its own file handle).
    pub io_threads: usize,
    /// Layers ahead whose experts are predicted and prefetched (0 = no prefetch).
    pub lookahead: usize,
    /// Give slot memory back when free RAM drops below the headroom.
    pub elastic: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        StreamConfig { cache_bytes: None, headroom: 3 << 29, io_threads: 4, lookahead: 2, elastic: true }
    }
}

/// Counters since the streamer was created.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStats {
    /// Selected experts found in RAM.
    pub hits: u64,
    /// Selected experts read on demand.
    pub demand_reads: u64,
    /// Selected experts that a prefetch had loaded (or was loading).
    pub prefetch_hits: u64,
    /// Prefetches issued / evicted unused.
    pub prefetch_reads: u64,
    pub prefetch_wasted: u64,
    pub bytes_read: u64,
    /// Time the compute thread waited for reads.
    pub wait: Duration,
    /// Slots across all layers, and slots holding memory.
    pub slots: usize,
    pub slots_allocated: usize,
    /// Reads bypass the OS file cache.
    pub direct: bool,
}

impl StreamStats {
    pub fn summary(&self) -> String {
        let sel = self.hits + self.demand_reads;
        format!(
            "experts: {:.1}% from RAM ({} prefetched in time), {} demand reads, {} prefetches ({} unused), {:.2} GB read, {:.2}s waiting, {}/{} slots in use, {} reads",
            if sel > 0 { 100.0 * self.hits as f64 / sel as f64 } else { 0.0 },
            self.prefetch_hits,
            self.demand_reads,
            self.prefetch_reads,
            self.prefetch_wasted,
            self.bytes_read as f64 / 1e9,
            self.wait.as_secs_f64(),
            self.slots_allocated,
            self.slots,
            if self.direct { "direct" } else { "cached (the file system refused direct reads)" },
        )
    }
}

/// Where one projection of an expert lives in the file and in a slot.
#[derive(Clone, Copy)]
struct Part {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    /// file offset of the projection's bytes, and the 4 KiB-aligned span around them
    offset: u64,
    span_start: u64,
    span_len: usize,
    /// where the span starts in the slot buffer
    slot_off: usize,
}

const EMPTY: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;

#[derive(Clone, Copy)]
struct SlotMeta {
    expert: i32,
    state: u8,
    pins: u32,
    count: u32,
    epoch: u64,
    last_use: u64,
    /// loaded by a prefetch for this token and not used since
    prefetched_for: Option<u64>,
}

impl SlotMeta {
    fn value(&self, epoch: u64) -> u32 {
        self.count.checked_shr((epoch - self.epoch.min(epoch)).min(31) as u32).unwrap_or(0)
    }
}

struct PoolMeta {
    /// expert -> slot (-1 = not resident)
    slot_of: Vec<i32>,
    slots: Vec<SlotMeta>,
    /// slots that may hold memory (elastic shrinking lowers it)
    capacity: usize,
    /// the last token this layer ran for: older predictions for it are stale
    ran_token: u64,
}

/// The expert cache of one MoE layer.
struct Pool {
    parts: Vec<[Part; 3]>,
    slot_bytes: usize,
    bufs: Vec<UnsafeCell<Option<AlignedBuf>>>,
    meta: Mutex<PoolMeta>,
    ready: Condvar,
}

// SAFETY: a slot buffer is written only by the I/O thread that holds it LOADING, freed or
// allocated only under `meta` while unpinned and not LOADING, and read only while pinned
// and READY.
unsafe impl Sync for Pool {}

enum Job {
    Demand { layer: usize, expert: usize, slot: usize },
    Prefetch { layer: usize, expert: usize, token: u64 },
}

struct Queues {
    demand: VecDeque<Job>,
    /// predictions, nearest layer first
    prefetch: VecDeque<(usize, Job)>,
    stop: bool,
}

struct Shared {
    pools: Vec<Option<Pool>>,
    queues: Mutex<Queues>,
    work: Condvar,
    token: AtomicU64,
    stats: Mutex<StreamStats>,
    /// the mapped file, for the fallback copy when a direct read fails
    model: Arc<Model>,
    failed: AtomicBool,
}

/// TokenWing-style RAM expert cache fed from the SSD (see the module docs).
pub struct ExpertStreamer {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub config: StreamConfig,
    last_elastic: Mutex<Instant>,
}

/// The experts of one layer that a batch uses, pinned in RAM until released.
pub struct Acquired {
    layer: usize,
    experts: Vec<usize>,
}

impl ExpertStreamer {
    /// Build the cache for every MoE layer of `model` (read from `path`). Fails when the
    /// model has no MoE layers or the file cannot be opened.
    pub fn new(model: Arc<Model>, path: PathBuf, config: StreamConfig, other_bytes: u64) -> crate::Result<Self> {
        let base = model.gguf.data().as_ptr() as u64;
        let mut pools: Vec<Option<Pool>> = Vec::with_capacity(model.layers.len());
        let mut layer_slot_bytes = Vec::new();
        for l in &model.layers {
            let Ffn::Moe(m) = &l.ffn else {
                pools.push(None);
                continue;
            };
            let mut parts = Vec::with_capacity(m.experts.len());
            let mut slot_bytes = 0usize;
            for e in &m.experts {
                let mut off = 0usize;
                let mut ps = [None; 3];
                for (i, w) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                    let offset = w.data().as_ptr() as u64 - base;
                    let (s, end) = aligned_span(offset, w.size_bytes() as u64);
                    ps[i] = Some(Part {
                        ty: w.ty,
                        rows: w.rows,
                        cols: w.cols,
                        offset,
                        span_start: s,
                        span_len: (end - s) as usize,
                        slot_off: off,
                    });
                    off += (end - s) as usize;
                }
                slot_bytes = slot_bytes.max(off);
                parts.push(ps.map(|p| p.unwrap()));
            }
            layer_slot_bytes.push((slot_bytes, m.experts.len(), m.n_used));
            pools.push(Some(Pool {
                parts,
                slot_bytes,
                bufs: Vec::new(),
                meta: Mutex::new(PoolMeta { slot_of: vec![-1; m.experts.len()], slots: Vec::new(), capacity: 0, ran_token: 0 }),
                ready: Condvar::new(),
            }));
        }
        if layer_slot_bytes.is_empty() {
            crate::error::bail!(Unsupported, "expert streaming needs a mixture-of-experts model");
        }
        // slots per layer from the RAM budget: equal shares, never fewer than the experts
        // one token selects plus room for the reads in flight
        let budget = config.cache_bytes.unwrap_or_else(|| {
            let avail = mem_info().map(|m| m.available).unwrap_or(4 << 30);
            avail.saturating_sub(config.headroom).saturating_sub(other_bytes)
        });
        let per_layer_bytes: u64 = layer_slot_bytes.iter().map(|&(b, _, _)| b as u64).sum();
        let share = budget.checked_div(per_layer_bytes).unwrap_or(0) as usize;
        let io_threads = config.io_threads.max(1);
        let mut n_slots_total = 0;
        for (i, p) in pools.iter_mut().flatten().enumerate() {
            let (_, n_expert, n_used) = layer_slot_bytes[i];
            let min = (n_used + io_threads + 2).min(n_expert);
            let n = share.clamp(min, n_expert);
            p.bufs = (0..n).map(|_| UnsafeCell::new(None)).collect();
            let meta = p.meta.get_mut().unwrap();
            meta.slots = vec![SlotMeta { expert: -1, state: EMPTY, pins: 0, count: 0, epoch: 0, last_use: 0, prefetched_for: None }; n];
            meta.capacity = n;
            n_slots_total += n;
        }

        // one file handle per I/O thread: on Windows reads through one synchronous handle
        // are serialized, so a shared handle would read one expert at a time
        let mut files = Vec::with_capacity(io_threads);
        for _ in 0..io_threads {
            files.push(DirectFile::open(&path)?);
        }
        let direct = files.iter().all(|f| f.direct);
        let shared = Arc::new(Shared {
            pools,
            queues: Mutex::new(Queues { demand: VecDeque::new(), prefetch: VecDeque::new(), stop: false }),
            work: Condvar::new(),
            token: AtomicU64::new(1),
            stats: Mutex::new(StreamStats { slots: n_slots_total, direct, ..Default::default() }),
            model,
            failed: AtomicBool::new(false),
        });
        let threads = files
            .into_iter()
            .enumerate()
            .map(|(i, f)| {
                let sh = shared.clone();
                std::thread::Builder::new().name(format!("rie-io-{i}")).spawn(move || io_thread(sh, f)).expect("spawn I/O thread")
            })
            .collect();
        Ok(ExpertStreamer { shared, threads, config, last_elastic: Mutex::new(Instant::now()) })
    }

    /// Whether `layer` streams its experts.
    pub fn streams(&self, layer: usize) -> bool {
        self.shared.pools.get(layer).is_some_and(|p| p.is_some())
    }

    /// Advance the token clock by `n` evaluated tokens (decay of the use counts).
    pub fn advance(&self, n: usize) {
        self.shared.token.fetch_add(n as u64, Ordering::Relaxed);
        if self.config.elastic {
            self.elastic_check();
        }
    }

    pub fn stats(&self) -> StreamStats {
        let mut s = *self.shared.stats.lock().unwrap();
        s.slots_allocated = self
            .shared
            .pools
            .iter()
            .flatten()
            .map(|p| {
                let _m = p.meta.lock().unwrap();
                // SAFETY: reading the Option discriminant under the lock
                p.bufs.iter().filter(|b| unsafe { (*b.get()).is_some() }).count()
            })
            .sum();
        s
    }

    /// Queue reads of the experts predicted for `layer` (nearest layers first). Experts
    /// already resident or being read are skipped.
    pub fn prefetch(&self, layer: usize, experts: &[usize], distance: usize) {
        let Some(Some(pool)) = self.shared.pools.get(layer) else { return };
        let token = self.shared.token.load(Ordering::Relaxed);
        let wanted: Vec<usize> = {
            let m = pool.meta.lock().unwrap();
            experts.iter().copied().filter(|&e| e < m.slot_of.len() && m.slot_of[e] < 0).collect()
        };
        if wanted.is_empty() {
            return;
        }
        let mut q = self.shared.queues.lock().unwrap();
        // keep the queue ordered by distance: nearer predictions first
        let pos = q.prefetch.iter().position(|(d, _)| *d > distance).unwrap_or(q.prefetch.len());
        for (k, e) in wanted.into_iter().enumerate() {
            q.prefetch.insert(pos + k, (distance, Job::Prefetch { layer, expert: e, token }));
        }
        drop(q);
        self.shared.work.notify_all();
    }

    /// Pin the experts `experts` of `layer` for computing, starting demand reads for those
    /// not in RAM. The predictions still queued for this layer are dropped. At most
    /// [`ExpertStreamer::window`] experts may be held at once.
    pub fn acquire(&self, layer: usize, experts: &[usize]) -> Acquired {
        let sh = &*self.shared;
        let pool = sh.pools[layer].as_ref().expect("streamed layer");
        let token = sh.token.load(Ordering::Relaxed);
        {
            let mut q = sh.queues.lock().unwrap();
            q.prefetch.retain(|(_, j)| !matches!(j, Job::Prefetch { layer: l, .. } if *l == layer));
        }
        let mut demand = Vec::new();
        {
            let mut m = pool.meta.lock().unwrap();
            m.ran_token = m.ran_token.max(token);
            let mut stats = sh.stats.lock().unwrap();
            for &e in experts {
                let s = m.slot_of[e];
                if s >= 0 {
                    let slot = &mut m.slots[s as usize];
                    slot.pins += 1;
                    stats.hits += 1;
                    if slot.prefetched_for.is_some() {
                        stats.prefetch_hits += 1;
                    }
                    continue;
                }
                drop(stats);
                let slot = loop {
                    match victim(pool, &mut m, token, true) {
                        Some(v) => break v,
                        // every slot is pinned or loading: wait for a read to finish
                        None => m = pool.ready.wait(m).unwrap(),
                    }
                };
                let wasted = claim(pool, &mut m, slot, e, false, token);
                m.slots[slot].pins = 1;
                demand.push(Job::Demand { layer, expert: e, slot });
                stats = sh.stats.lock().unwrap();
                stats.demand_reads += 1;
                stats.prefetch_wasted += wasted as u64;
            }
        }
        if !demand.is_empty() {
            let mut q = sh.queues.lock().unwrap();
            q.demand.extend(demand);
            drop(q);
            sh.work.notify_all();
        }
        Acquired { layer, experts: experts.to_vec() }
    }

    /// Most experts one layer may hold pinned at once (the rest of the slots serve reads
    /// in flight).
    pub fn window(&self, layer: usize) -> usize {
        let pool = self.shared.pools[layer].as_ref().expect("streamed layer");
        let n = pool.meta.lock().unwrap().slots.len();
        n.saturating_sub(self.config.io_threads.max(1) + 1).max(1)
    }

    /// Experts of `layer` already in RAM (or being read).
    pub fn resident(&self, layer: usize, experts: &[usize]) -> Vec<bool> {
        let pool = self.shared.pools[layer].as_ref().expect("streamed layer");
        let m = pool.meta.lock().unwrap();
        experts.iter().map(|&e| m.slot_of[e] >= 0).collect()
    }

    /// Wait until expert `expert` (pinned by `acquire`) is in RAM and return views of its
    /// gate, up and down projections, valid until `release`.
    pub fn weights(&self, acq: &Acquired, expert: usize) -> [Weight; 3] {
        let sh = &*self.shared;
        let pool = sh.pools[acq.layer].as_ref().expect("streamed layer");
        let mut m = pool.meta.lock().unwrap();
        let t0 = Instant::now();
        let mut waited = false;
        loop {
            let s = m.slot_of[expert];
            assert!(s >= 0, "expert {expert} of layer {} is not pinned", acq.layer);
            if m.slots[s as usize].state == READY {
                break;
            }
            waited = true;
            m = pool.ready.wait(m).unwrap();
        }
        if waited {
            sh.stats.lock().unwrap().wait += t0.elapsed();
        }
        let slot = m.slot_of[expert] as usize;
        // SAFETY: the slot is pinned and READY, so its buffer is allocated and unchanging.
        let buf = unsafe { (*pool.bufs[slot].get()).as_ref().expect("allocated slot").as_ptr() };
        pool.parts[expert].map(|p| {
            let len = p.ty.row_bytes(p.cols) * p.rows;
            // SAFETY: the bytes stay valid while pinned; `release` unpins.
            unsafe {
                let data = std::slice::from_raw_parts(buf.add(p.slot_off + (p.offset - p.span_start) as usize), len);
                Weight::from_raw(p.ty, p.rows, p.cols, data)
            }
        })
    }

    /// Unpin the experts of `acq` and count their use.
    pub fn release(&self, acq: Acquired) {
        let sh = &*self.shared;
        let pool = sh.pools[acq.layer].as_ref().expect("streamed layer");
        let token = sh.token.load(Ordering::Relaxed);
        let epoch = token / 64;
        let mut m = pool.meta.lock().unwrap();
        for &e in &acq.experts {
            let s = m.slot_of[e];
            if s < 0 {
                continue;
            }
            let slot = &mut m.slots[s as usize];
            slot.pins = slot.pins.saturating_sub(1);
            slot.count = slot.value(epoch) + 1;
            slot.epoch = epoch;
            slot.last_use = token;
            slot.prefetched_for = None;
        }
        drop(m);
        pool.ready.notify_all();
    }

    /// Give slot memory back while free RAM is below half the headroom, and allow it to
    /// grow back when there is room again. Checked at most twice a second.
    fn elastic_check(&self) {
        {
            let mut last = self.last_elastic.lock().unwrap();
            if last.elapsed() < Duration::from_millis(500) {
                return;
            }
            *last = Instant::now();
        }
        let Some(mem) = mem_info() else { return };
        let low = mem.available < self.config.headroom / 2;
        for pool in self.shared.pools.iter().flatten() {
            let mut m = pool.meta.lock().unwrap();
            let n = m.slots.len();
            if low {
                // free the coldest unpinned slot of every layer per check
                let epoch = self.shared.token.load(Ordering::Relaxed) / 64;
                let victim = (0..n)
                    .filter(|&i| m.slots[i].pins == 0 && m.slots[i].state != LOADING && unsafe { (*pool.bufs[i].get()).is_some() })
                    .min_by_key(|&i| (m.slots[i].value(epoch), m.slots[i].last_use));
                if let Some(v) = victim {
                    let e = m.slots[v].expert;
                    if e >= 0 {
                        m.slot_of[e as usize] = -1;
                    }
                    m.slots[v] = SlotMeta { expert: -1, state: EMPTY, pins: 0, count: 0, epoch: 0, last_use: 0, prefetched_for: None };
                    // SAFETY: unpinned and not loading, under the lock
                    unsafe { *pool.bufs[v].get() = None };
                    m.capacity = m.capacity.saturating_sub(1).max(1);
                }
            } else if mem.available > self.config.headroom * 2 && m.capacity < n {
                m.capacity += 1;
            }
        }
    }
}

impl Drop for ExpertStreamer {
    fn drop(&mut self) {
        self.shared.queues.lock().unwrap().stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Pick a slot to (re)fill: an empty slot within the capacity first, else the unpinned
/// ready slot of lowest value (ties: least recently used, then lower expert id). A
/// prefetch (`demand == false`) does not evict another prefetch of the same token.
fn victim(pool: &Pool, m: &mut PoolMeta, token: u64, demand: bool) -> Option<usize> {
    let allocated = |i: usize| unsafe { (*pool.bufs[i].get()).is_some() };
    let n_alloc = (0..m.slots.len()).filter(|&i| allocated(i)).count();
    if let Some(i) = (0..m.slots.len()).find(|&i| m.slots[i].state == EMPTY && allocated(i)) {
        return Some(i);
    }
    if n_alloc < m.capacity {
        if let Some(i) = (0..m.slots.len()).find(|&i| m.slots[i].state == EMPTY) {
            return Some(i);
        }
    }
    let epoch = token / 64;
    let evict = (0..m.slots.len())
        .filter(|&i| {
            let s = &m.slots[i];
            s.state == READY && s.pins == 0 && allocated(i) && (demand || s.prefetched_for != Some(token))
        })
        .min_by_key(|&i| (m.slots[i].value(epoch), m.slots[i].last_use, m.slots[i].expert));
    if evict.is_some() || !demand {
        return evict;
    }
    // a demand read must make progress even after the elastic check shrank the cache
    (0..m.slots.len()).find(|&i| m.slots[i].state == EMPTY)
}

/// Assign `slot` to `expert` (LOADING), allocating its buffer if needed. Returns true
/// when this evicts a prefetched expert that was never used.
fn claim(pool: &Pool, m: &mut PoolMeta, slot: usize, expert: usize, prefetch: bool, token: u64) -> bool {
    let old = m.slots[slot].expert;
    let wasted = old >= 0 && m.slots[slot].prefetched_for.is_some();
    if old >= 0 {
        m.slot_of[old as usize] = -1;
    }
    // SAFETY: the slot is unpinned and not loading, under the lock
    unsafe {
        let b = &mut *pool.bufs[slot].get();
        if b.is_none() {
            *b = Some(AlignedBuf::new(pool.slot_bytes));
        }
    }
    m.slot_of[expert] = slot as i32;
    m.slots[slot] = SlotMeta {
        expert: expert as i32,
        state: LOADING,
        pins: 0,
        count: 0,
        epoch: token / 64,
        last_use: token,
        prefetched_for: prefetch.then_some(token),
    };
    wasted
}

fn io_thread(sh: Arc<Shared>, file: DirectFile) {
    loop {
        let job = {
            let mut q = sh.queues.lock().unwrap();
            loop {
                if q.stop {
                    return;
                }
                if let Some(j) = q.demand.pop_front() {
                    break j;
                }
                if let Some((_, j)) = q.prefetch.pop_front() {
                    break j;
                }
                q = sh.work.wait(q).unwrap();
            }
        };
        let (layer, expert, slot) = match job {
            Job::Demand { layer, expert, slot } => (layer, expert, slot),
            Job::Prefetch { layer, expert, token } => {
                let pool = sh.pools[layer].as_ref().unwrap();
                let mut m = pool.meta.lock().unwrap();
                // stale (the layer already ran for that token) or already resident
                if m.ran_token >= token || m.slot_of[expert] >= 0 {
                    continue;
                }
                let Some(slot) = victim(pool, &mut m, token, false) else { continue };
                let wasted = claim(pool, &mut m, slot, expert, true, token);
                let mut st = sh.stats.lock().unwrap();
                st.prefetch_reads += 1;
                st.prefetch_wasted += wasted as u64;
                (layer, expert, slot)
            }
        };
        let pool = sh.pools[layer].as_ref().unwrap();
        // SAFETY: this thread holds the slot LOADING; nobody else touches its buffer.
        let buf = unsafe { (*pool.bufs[slot].get()).as_ref().expect("claimed slot").as_mut_ptr() };
        let mut bytes = 0u64;
        for p in &pool.parts[expert] {
            let need = (p.offset - p.span_start) as usize + p.ty.row_bytes(p.cols) * p.rows;
            // SAFETY: the span fits the slot (slot_bytes covers every expert's spans).
            let got = unsafe { file.read_raw(p.span_start, buf.add(p.slot_off), p.span_len) };
            match got {
                Ok(n) if n >= need => bytes += n as u64,
                _ => {
                    // fall back to the mapped file (the OS reads it through its cache)
                    if !sh.failed.swap(true, Ordering::Relaxed) {
                        eprintln!("rie: an expert read failed; reading through the memory map instead");
                    }
                    let base = sh.model.gguf.data();
                    let src = &base[p.offset as usize..p.offset as usize + need - (p.offset - p.span_start) as usize];
                    // SAFETY: within the slot, as above
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), buf.add(p.slot_off + (p.offset - p.span_start) as usize), src.len())
                    };
                    bytes += src.len() as u64;
                }
            }
        }
        {
            let mut m = pool.meta.lock().unwrap();
            m.slots[slot].state = READY;
        }
        sh.stats.lock().unwrap().bytes_read += bytes;
        pool.ready.notify_all();
    }
}

/// Bytes of the model that stay outside the expert cache and are touched every token
/// (everything but the routed experts and the PLE table).
pub fn non_expert_bytes(model: &Model) -> u64 {
    let mut n = model.token_embd.size_bytes() as u64;
    if !std::ptr::eq(model.output.data().as_ptr(), model.token_embd.data().as_ptr()) {
        n += model.output.size_bytes() as u64;
    }
    for l in &model.layers {
        n += l.non_routed_weights().iter().map(|w| w.size_bytes() as u64).sum::<u64>();
    }
    n
}

/// Bytes of all routed experts.
pub fn expert_bytes(model: &Model) -> u64 {
    model
        .layers
        .iter()
        .map(|l| match &l.ffn {
            Ffn::Moe(m) => m.experts.iter().map(|e| (e.gate.size_bytes() + e.up.size_bytes() + e.down.size_bytes()) as u64).sum(),
            Ffn::Dense(_) => 0,
        })
        .sum()
}

/// One aligned read size, for the reports.
pub const READ_ALIGN: usize = IO_ALIGN;
