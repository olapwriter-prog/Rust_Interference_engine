//! Low-latency fork/join thread pool.
//!
//! Token generation issues hundreds of small parallel regions per token (one per matrix
//! multiply), so wake-up latency dominates over throughput. Workers spin briefly on an
//! epoch counter after each job (sub-microsecond hand-off) and park when idle, so the pool
//! costs no battery between requests.
//!
//! Only the first `active` threads take part in a job. Prompt processing is compute-bound
//! and uses every thread; generation is bound by memory bandwidth and gets slower with too
//! many threads, so [`ThreadPool::decode`] finds the fastest count while generating.

use std::cell::UnsafeCell;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

type Trampoline = unsafe fn(*const (), usize);

struct Job {
    data: *const (),
    call: Trampoline,
}

/// One flag per worker on its own cache line: is it parked?
#[repr(align(128))]
#[derive(Default)]
struct Asleep(AtomicBool);

struct Inner {
    job: UnsafeCell<Job>,
    /// `job counter << 16 | threads taking part`. Workers outside the count never touch
    /// `job`, so the owner does not have to wait for them.
    epoch: AtomicU64,
    pending: AtomicUsize,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    asleep: Vec<Asleep>,
    spin: Duration,
}

const COUNT_BITS: u32 = 16;
const COUNT_MASK: u64 = (1 << COUNT_BITS) - 1;

// SAFETY: `job` is only written by the owner thread while no job is in flight (all taking
// part have decremented `pending`) and read only by workers counted in the new epoch.
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct ThreadPool {
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
    workers: Vec<Thread>,
    n_threads: usize,
    active: AtomicUsize,
    batch: AtomicUsize,
    tuner: Mutex<DecodeTuner>,
    busy: AtomicBool,
}

#[derive(Debug, Clone)]
pub struct PoolConfig {
    pub n_threads: usize,
    /// Logical cores to pin worker threads to (empty: no pinning).
    pub cores: Vec<usize>,
    /// How long idle workers spin before sleeping.
    pub spin: Duration,
}

unsafe fn trampoline<F: Fn(usize) + Sync>(data: *const (), tid: usize) {
    (*(data as *const F))(tid)
}

impl ThreadPool {
    pub fn new(cfg: PoolConfig) -> Self {
        let n = cfg.n_threads.clamp(1, COUNT_MASK as usize);
        let inner = Arc::new(Inner {
            job: UnsafeCell::new(Job { data: std::ptr::null(), call: trampoline::<fn(usize)> }),
            epoch: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            asleep: (0..n).map(|_| Asleep::default()).collect(),
            spin: cfg.spin,
        });
        let mut handles = Vec::with_capacity(n - 1);
        for tid in 1..n {
            let inner = inner.clone();
            let cores = cfg.cores.clone();
            let h = std::thread::Builder::new()
                .name(format!("rie-worker-{tid}"))
                .stack_size(256 * 1024)
                .spawn(move || {
                    if !cores.is_empty() {
                        crate::cpu::pin_current_thread(&cores);
                    } else {
                        crate::cpu::spread_over_groups(tid, n);
                    }
                    crate::cpu::boost_current_thread();
                    worker_loop(&inner, tid)
                })
                .expect("failed to spawn worker thread");
            handles.push(h);
        }
        let workers = handles.iter().map(|h| h.thread().clone()).collect();
        ThreadPool {
            inner,
            handles,
            workers,
            n_threads: n,
            active: AtomicUsize::new(n),
            batch: AtomicUsize::new(n),
            tuner: Mutex::new(DecodeTuner::fixed(n)),
            busy: AtomicBool::new(false),
        }
    }

    /// Size of the pool (thread ids are always below this).
    pub fn n_threads(&self) -> usize {
        self.n_threads
    }

    /// Threads taking part in the next job.
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }

    /// Use the first `n` threads from now on; the others park.
    pub fn set_active(&self, n: usize) {
        self.active.store(n.clamp(1, self.n_threads), Ordering::Relaxed);
    }

    /// Threads for everything but single-token passes.
    pub fn set_batch_threads(&self, n: usize) {
        self.batch.store(n.clamp(1, self.n_threads), Ordering::Relaxed);
        self.set_active(n);
    }

    /// Threads for single-token passes. With `tune`, `n` is only the starting point.
    pub fn set_decode_threads(&self, n: usize, tune: bool) {
        let n = n.clamp(1, self.n_threads);
        *self.tuner.lock().unwrap() = if tune { DecodeTuner::new(n, self.n_threads) } else { DecodeTuner::fixed(n) };
    }

    /// (prompt, generation) thread counts; the second is the best found so far.
    pub fn thread_split(&self) -> (usize, usize) {
        (self.batch.load(Ordering::Relaxed), self.tuner.lock().unwrap().best)
    }

    /// Run one single-token forward pass with the generation thread count. While tuning,
    /// its duration decides which count to try next.
    pub fn decode<R>(&self, f: impl FnOnce() -> R) -> R {
        let n = self.tuner.lock().unwrap().current;
        self.set_active(n);
        let t0 = Instant::now();
        let r = f();
        self.tuner.lock().unwrap().record(t0.elapsed());
        self.set_active(self.batch.load(Ordering::Relaxed));
        r
    }

    /// Run `f(tid)` on every active thread (the caller acts as thread 0) and wait.
    pub fn run<F: Fn(usize) + Sync>(&self, f: F) {
        let active = self.active();
        if active == 1 {
            f(0);
            return;
        }
        if self.busy.swap(true, Ordering::Acquire) {
            // Re-entrant or concurrent use: degrade gracefully to serial execution.
            f(0);
            return;
        }
        let inner = &*self.inner;
        unsafe {
            *inner.job.get() = Job { data: &f as *const F as *const (), call: trampoline::<F> };
        }
        inner.pending.store(active - 1, Ordering::SeqCst);
        let count = (inner.epoch.load(Ordering::Relaxed) >> COUNT_BITS) + 1;
        inner.epoch.store(count << COUNT_BITS | active as u64, Ordering::SeqCst);
        // SeqCst alone orders this store before the loads below (and the parking worker's flag
        // before its second look). QEMU's ARM emulation on x86 lets them pass each other
        // without an explicit fence, which loses a wake-up now and then.
        fence(Ordering::SeqCst);
        for tid in 1..active {
            if inner.asleep[tid].0.load(Ordering::SeqCst) {
                self.workers[tid - 1].unpark();
            }
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        let mut spins = 0u32;
        while inner.pending.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        self.busy.store(false, Ordering::Release);
        if let Err(e) = res {
            std::panic::resume_unwind(e);
        }
        if inner.panicked.swap(false, Ordering::SeqCst) {
            panic!("a worker thread panicked");
        }
    }

    /// Parallel loop over `n` items with dynamic (work-stealing style) scheduling:
    /// threads grab chunks of `grain` items from a shared counter, so faster cores
    /// automatically process more of the work.
    pub fn for_each<F: Fn(usize, usize) + Sync>(&self, n: usize, grain: usize, f: F) {
        let grain = grain.max(1);
        if n == 0 {
            return;
        }
        if self.active() == 1 || n <= grain {
            for i in 0..n {
                f(i, 0);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        self.run(|tid| loop {
            let start = next.fetch_add(grain, Ordering::Relaxed);
            if start >= n {
                break;
            }
            for i in start..(start + grain).min(n) {
                f(i, tid);
            }
        });
    }
}

fn worker_loop(inner: &Inner, tid: usize) {
    let mut seen = 0u64;
    loop {
        // Wait for a job this worker takes part in: spin first, then park.
        let start = Instant::now();
        let mut iters = 0u32;
        let mut spinning = true;
        loop {
            if inner.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let e = inner.epoch.load(Ordering::SeqCst);
            if e != seen {
                seen = e;
                if tid < (e & COUNT_MASK) as usize {
                    break;
                }
            }
            if spinning {
                std::hint::spin_loop();
                iters += 1;
                spinning = iters % 256 != 0 || start.elapsed() <= inner.spin;
            } else {
                // Announce, then look again: the owner publishes the epoch before it reads
                // the flag, so one of the two always sees the other (no lost wake-up).
                inner.asleep[tid].0.store(true, Ordering::SeqCst);
                fence(Ordering::SeqCst); // see `run`
                let e = inner.epoch.load(Ordering::SeqCst);
                let mine = e != seen && tid < (e & COUNT_MASK) as usize;
                if !mine && !inner.shutdown.load(Ordering::SeqCst) {
                    std::thread::park();
                }
                inner.asleep[tid].0.store(false, Ordering::SeqCst);
            }
        }
        let (data, call) = unsafe {
            let j = &*inner.job.get();
            (j.data, j.call)
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { call(data, tid) }));
        if r.is_err() {
            inner.panicked.store(true, Ordering::SeqCst);
        }
        inner.pending.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        self.workers.iter().for_each(|w| w.unpark());
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Finds the fastest thread count for generation while generating.
///
/// The best count depends on the model and the machine: small models are fastest on the
/// performance cores alone, large ones also gain from a few efficiency cores, and servers
/// with many memory channels from many more. Starting from the default, the tuner walks up
/// while that is clearly faster, and otherwise tries walking down.
#[derive(Debug)]
struct DecodeTuner {
    max: usize,
    current: usize,
    best: usize,
    best_time: Option<Duration>,
    samples: Vec<Duration>,
    up: bool,
    moved: bool,
    done: bool,
}

impl DecodeTuner {
    /// Passes per count; the first one (threads waking up) is not counted.
    const SAMPLES: usize = 5;

    fn new(start: usize, max: usize) -> Self {
        let start = start.clamp(1, max);
        DecodeTuner { max, current: start, best: start, best_time: None, samples: Vec::new(), up: true, moved: false, done: max == 1 }
    }

    fn fixed(n: usize) -> Self {
        DecodeTuner { done: true, ..Self::new(n, n) }
    }

    /// Next count in the walking direction (single steps on small machines, ~1/4 on servers).
    fn next(&self) -> Option<usize> {
        let step = (self.best / 4).max(1);
        if self.up {
            (self.best < self.max).then(|| (self.best + step).min(self.max))
        } else {
            (self.best > 1).then(|| self.best - step)
        }
    }

    fn record(&mut self, t: Duration) {
        if self.done {
            return;
        }
        self.samples.push(t);
        // give up early on a count that is far slower: every extra pass costs the user time
        let hopeless = self.best_time.is_some_and(|b| match self.samples.len() {
            1 => t > b * 3 / 2,
            3 => self.samples[1..].iter().all(|&s| s > b * 5 / 4),
            _ => false,
        });
        if self.samples.len() < Self::SAMPLES && !hopeless {
            return;
        }
        let mut s = self.samples.split_off(usize::from(self.samples.len() > 1));
        self.samples.clear();
        s.sort();
        let time = s[s.len() / 2 - usize::from(s.len() % 2 == 0)];
        // more threads must pay for themselves (3%); fewer may be as fast
        let better = match self.best_time {
            None => true,
            Some(b) if self.up => time < b * 97 / 100,
            Some(b) => time < b * 99 / 100,
        };
        if better {
            self.moved |= self.best_time.is_some();
            self.best = self.current;
            self.best_time = Some(time);
        } else if self.up && !self.moved {
            self.up = false;
        } else {
            self.done = true;
        }
        match self.next() {
            Some(n) if !self.done => self.current = n,
            None if self.up && !self.moved => {
                self.up = false;
                match self.next() {
                    Some(n) => self.current = n,
                    None => self.done = true,
                }
            }
            _ => self.done = true,
        }
        if self.done {
            self.current = self.best;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_on_all_threads_repeatedly() {
        let pool = ThreadPool::new(PoolConfig { n_threads: 4, cores: vec![], spin: Duration::from_micros(50) });
        for round in 0..2000 {
            let hits = AtomicUsize::new(0);
            pool.run(|_| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(hits.load(Ordering::Relaxed), 4, "round {round}");
            if round % 500 == 0 {
                std::thread::sleep(Duration::from_millis(2)); // exercise the sleep path
            }
        }
    }

    #[test]
    fn for_each_covers_every_index_once() {
        let pool = ThreadPool::new(PoolConfig { n_threads: 3, cores: vec![], spin: Duration::from_micros(10) });
        let counts: Vec<AtomicUsize> = (0..1003).map(|_| AtomicUsize::new(0)).collect();
        pool.for_each(counts.len(), 7, |i, _| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn active_count_can_change_between_jobs() {
        let pool = ThreadPool::new(PoolConfig { n_threads: 5, cores: vec![], spin: Duration::from_micros(20) });
        for round in 0..3000usize {
            let active = 1 + round * 7 % 5;
            pool.set_active(active);
            let seen: Vec<AtomicUsize> = (0..5).map(|_| AtomicUsize::new(0)).collect();
            pool.run(|tid| {
                seen[tid].fetch_add(1, Ordering::Relaxed);
            });
            for (tid, s) in seen.iter().enumerate() {
                assert_eq!(s.load(Ordering::Relaxed), usize::from(tid < active), "round {round} tid {tid}");
            }
            if round % 300 == 0 {
                std::thread::sleep(Duration::from_millis(1)); // let the workers park
            }
        }
    }

    /// Run the tuner against a made-up machine where `cost(n)` is the time per token.
    fn tuned(start: usize, max: usize, cost: impl Fn(usize) -> f64) -> usize {
        let mut t = DecodeTuner::new(start, max);
        for _ in 0..500 {
            t.record(Duration::from_secs_f64(cost(t.current) * 1e-3));
        }
        assert!(t.done);
        assert_eq!(t.current, t.best);
        t.best
    }

    #[test]
    fn tuner_finds_the_fastest_count() {
        assert_eq!(tuned(4, 10, |n| [0., 40., 21., 15., 12., 14., 15., 18., 20., 25., 30.][n]), 4);
        assert_eq!(tuned(4, 10, |n| [0., 90., 70., 65., 64., 58., 52., 55., 60., 70., 99.][n]), 6);
        assert_eq!(tuned(4, 4, |n| [0., 20., 11., 9., 14.][n]), 3);
        assert_eq!(tuned(1, 1, |_| 5.0), 1);
        // a server that scales up to 32 threads
        let n = tuned(8, 64, |n| 100.0 / n.min(32) as f64 + 0.01 * n as f64);
        assert!((30..=40).contains(&n), "{n}");
    }
}
