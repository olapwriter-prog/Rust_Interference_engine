//! SoC topology discovery and thread placement for heterogeneous (big.LITTLE / DynamIQ)
//! mobile CPUs.
//!
//! Modern phone SoCs mix 2–4 kinds of cores, e.g.
//!   * Snapdragon 8 Elite: 2× Oryon Prime @4.32 GHz + 6× Oryon Perf @3.53 GHz
//!   * Snapdragon 8 Gen 3:  1× X4 + 5× A720 + 2× A520
//!   * Dimensity 9400:      1× X925 + 3× X4 + 4× A720
//!   * Tensor G4:           1× X4 + 3× A720 + 4× A520
//!   * Exynos 2400:         1× X4 + 5× A720 + 4× A520
//!   * Apple A17 Pro/A18:   2× P + 4× E
//!
//! Running matrix kernels on efficiency cores (A5xx) makes every barrier wait for the
//! slowest thread, so by default we use only the performance cores, pin worker threads to
//! them, and hand out work dynamically so faster cores take more chunks.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKind {
    Prime,
    Performance,
    Efficiency,
}

#[derive(Debug, Clone)]
pub struct Cluster {
    pub kind: CoreKind,
    pub cores: Vec<usize>,
    pub max_freq_khz: u64,
    pub capacity: Option<u32>,
    pub uarch: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub soc: Option<String>,
    pub n_logical: usize,
    pub clusters: Vec<Cluster>,
}

impl fmt::Display for CpuTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(s) = &self.soc {
            writeln!(f, "SoC: {s}")?;
        }
        writeln!(f, "logical CPUs: {}", self.n_logical)?;
        for c in &self.clusters {
            write!(f, "  {:?}: {} core(s) {:?}", c.kind, c.cores.len(), c.cores)?;
            if c.max_freq_khz > 0 {
                write!(f, " @ {:.2} GHz", c.max_freq_khz as f64 / 1e6)?;
            }
            if let Some(u) = c.uarch {
                write!(f, " [{u}]")?;
            }
            if let Some(cap) = c.capacity {
                write!(f, " capacity={cap}")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// Logical CPUs in each Windows processor group (one entry elsewhere). Windows splits
/// machines with more than 64 logical CPUs into groups, and `available_parallelism` counts
/// only the caller's group.
pub fn processor_groups() -> Vec<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetActiveProcessorCount, GetActiveProcessorGroupCount};
        // SAFETY: plain queries.
        let n = unsafe { GetActiveProcessorGroupCount() };
        let v: Vec<usize> = (0..n).map(|g| unsafe { GetActiveProcessorCount(g) } as usize).collect();
        if v.len() > 1 && v.iter().all(|&c| c > 0) {
            return v;
        }
    }
    vec![std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)]
}

/// Logical CPUs this process may use: `available_parallelism`, or on a multi-group Windows
/// machine every active processor of every group.
pub fn usable_cpus() -> usize {
    let g = processor_groups();
    if g.len() > 1 {
        g.iter().sum()
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// The group thread `tid` of `n` goes to: groups get threads in proportion to their size.
pub fn group_for(tid: usize, n: usize, sizes: &[usize]) -> usize {
    let total: usize = sizes.iter().sum::<usize>().max(1);
    let mut start = 0usize;
    for (g, &size) in sizes.iter().enumerate() {
        start += size;
        // threads below n·(cumulative size)/total belong to groups up to g
        if tid < (n * start).div_ceil(total) {
            return g;
        }
    }
    sizes.len().saturating_sub(1)
}

/// Place worker `tid` of `n` on a processor group (multi-group Windows machines only;
/// Windows Server 2019 and older keep a process's threads in one group otherwise).
pub fn spread_over_groups(tid: usize, n: usize) {
    #[cfg(windows)]
    {
        let sizes = processor_groups();
        if sizes.len() > 1 {
            use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadGroupAffinity};
            let g = group_for(tid, n, &sizes);
            let mask = if sizes[g] >= usize::BITS as usize { usize::MAX } else { (1usize << sizes[g]) - 1 };
            let aff = GROUP_AFFINITY { Mask: mask, Group: g as u16, Reserved: [0; 3] };
            // SAFETY: sets the calling thread's own affinity to an existing group.
            unsafe { SetThreadGroupAffinity(GetCurrentThread(), &aff, std::ptr::null_mut()) };
        }
    }
    #[cfg(not(windows))]
    let _ = (tid, n);
}

impl CpuTopology {
    pub fn detect() -> Self {
        let n_logical = usable_cpus();
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(t) = linux::detect(n_logical) {
            return t;
        }
        #[cfg(any(target_os = "ios", target_os = "macos"))]
        if let Some(t) = apple::detect(n_logical) {
            return t;
        }
        #[cfg(windows)]
        if let Some(t) = windows::detect(n_logical) {
            return t;
        }
        CpuTopology {
            soc: None,
            n_logical,
            clusters: vec![Cluster {
                kind: CoreKind::Performance,
                cores: (0..n_logical).collect(),
                max_freq_khz: 0,
                capacity: None,
                uarch: None,
            }],
        }
    }

    /// Logical core ids of all non-efficiency cores, fastest first.
    pub fn performance_cores(&self) -> Vec<usize> {
        let v: Vec<usize> = self.clusters.iter().filter(|c| c.kind != CoreKind::Efficiency).flat_map(|c| c.cores.iter().copied()).collect();
        if v.is_empty() {
            (0..self.n_logical).collect()
        } else {
            v
        }
    }

    /// Default thread count for generation: the performance cores, capped at 8, where the
    /// memory bandwidth of phones and laptops is saturated. Only a starting point: the pool
    /// tunes the count while generating (servers with more memory channels go higher).
    pub fn recommended_threads(&self) -> usize {
        // never more than the CPUs the process may actually use (affinity and container
        // CPU quotas, as reported by `available_parallelism`)
        self.performance_cores().len().min(self.n_logical).clamp(1, 8)
    }

    /// Default thread count for prompt processing, which is compute-bound: every physical
    /// core, on phones only the performance cores (heat and battery).
    pub fn batch_threads(&self) -> usize {
        let perf = self.performance_cores().len();
        let all: usize = self.clusters.iter().map(|c| c.cores.len()).sum();
        let phone = cfg!(any(target_os = "android", target_os = "ios"));
        (if phone { perf.min(8) } else { all }).clamp(1, self.n_logical.max(1))
    }

    /// Whether explicit core pinning is possible on this OS.
    pub fn can_pin(&self) -> bool {
        cfg!(any(target_os = "linux", target_os = "android")) && self.clusters.iter().any(|c| c.max_freq_khz > 0)
    }

    /// Build clusters from per-core (id, max_freq_khz, capacity, uarch) tuples.
    pub fn from_cores(soc: Option<String>, n_logical: usize, cores: &[(usize, u64, Option<u32>, Option<&'static str>)]) -> Self {
        let mut clusters: Vec<Cluster> = Vec::new();
        for &(id, freq, cap, uarch) in cores {
            if let Some(c) = clusters.iter_mut().find(|c| c.max_freq_khz == freq && c.capacity == cap && c.uarch == uarch) {
                c.cores.push(id);
            } else {
                clusters.push(Cluster { kind: CoreKind::Performance, cores: vec![id], max_freq_khz: freq, capacity: cap, uarch });
            }
        }
        clusters.sort_by_key(|c| std::cmp::Reverse((c.capacity.unwrap_or(0), c.max_freq_khz)));
        let top_freq = clusters.first().map(|c| c.max_freq_khz).unwrap_or(0);
        let top_cap = clusters.iter().filter_map(|c| c.capacity).max();
        let n_clusters = clusters.len();
        for (i, c) in clusters.iter_mut().enumerate() {
            let little_uarch = matches!(c.uarch, Some(u) if u.contains("A53") || u.contains("A55") || u.contains("A510") || u.contains("A520") || u.contains("A35"));
            let low_cap = match (c.capacity, top_cap) {
                (Some(cap), Some(top)) => (cap as f32) < 0.45 * top as f32,
                _ => false,
            };
            let low_freq = top_freq > 0 && (c.max_freq_khz as f32) < 0.62 * top_freq as f32;
            if n_clusters > 1 && (little_uarch || low_cap || (low_freq && i == n_clusters - 1)) {
                c.kind = CoreKind::Efficiency;
            } else if i == 0 && n_clusters >= 3 && c.cores.len() <= 2 {
                c.kind = CoreKind::Prime;
            }
        }
        CpuTopology { soc, n_logical, clusters }
    }
}

/// Decode an Arm MIDR_EL1 value into a micro-architecture name.
pub fn uarch_from_midr(midr: u64) -> Option<&'static str> {
    let implementer = (midr >> 24) & 0xff;
    let part = (midr >> 4) & 0xfff;
    Some(match (implementer, part) {
        (0x41, 0xd03) => "Cortex-A53",
        (0x41, 0xd04) => "Cortex-A35",
        (0x41, 0xd05) => "Cortex-A55",
        (0x41, 0xd07) => "Cortex-A57",
        (0x41, 0xd08) => "Cortex-A72",
        (0x41, 0xd09) => "Cortex-A73",
        (0x41, 0xd0a) => "Cortex-A75",
        (0x41, 0xd0b) => "Cortex-A76",
        (0x41, 0xd0d) => "Cortex-A77",
        (0x41, 0xd41) => "Cortex-A78",
        (0x41, 0xd44) => "Cortex-X1",
        (0x41, 0xd46) => "Cortex-A510",
        (0x41, 0xd47) => "Cortex-A710",
        (0x41, 0xd48) => "Cortex-X2",
        (0x41, 0xd4b) => "Cortex-A78C",
        (0x41, 0xd4d) => "Cortex-A715",
        (0x41, 0xd4e) => "Cortex-X3",
        (0x41, 0xd80) => "Cortex-A520",
        (0x41, 0xd81) => "Cortex-A720",
        (0x41, 0xd82) => "Cortex-X4",
        (0x41, 0xd85) => "Cortex-X925",
        (0x41, 0xd87) => "Cortex-A725",
        (0x41, 0xd8a) => "C1-Nano",
        (0x41, 0xd8b) => "C1-Pro",
        (0x41, 0xd8c) => "C1-Ultra",
        (0x41, 0xd8e) => "C1-Premium",
        (0x51, 0x001) => "Qualcomm Oryon",
        (0x51, 0x002) => "Qualcomm Oryon",
        (0x51, 0x802) | (0x51, 0x804) => "Kryo Gold (A7x)",
        (0x51, 0x803) | (0x51, 0x805) => "Kryo Silver (A55)",
        (0x53, _) => "Samsung Exynos-M",
        (0x61, _) => "Apple",
        _ => return None,
    })
}

/// Keep the first usable logical CPU of every physical core.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn one_per_core(ids: &[usize], siblings: impl Fn(usize) -> Option<Vec<usize>>) -> Vec<usize> {
    let mut keep: Vec<usize> = Vec::new();
    for &id in ids {
        let taken = siblings(id).is_some_and(|s| s.iter().any(|x| *x != id && keep.contains(x)));
        if !taken {
            keep.push(id);
        }
    }
    keep
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux {
    use super::*;
    use std::fs;

    fn read_u64(path: &str) -> Option<u64> {
        let s = fs::read_to_string(path).ok()?;
        let s = s.trim();
        if let Some(hex) = s.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).ok()
        } else {
            s.parse().ok()
        }
    }

    fn parse_range(s: &str) -> Vec<usize> {
        let mut v = Vec::new();
        for part in s.trim().split(',') {
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    v.extend(a..=b);
                }
            } else if let Ok(a) = part.parse() {
                v.push(a);
            }
        }
        v
    }

    fn soc_name() -> Option<String> {
        #[cfg(target_os = "android")]
        {
            for key in ["ro.soc.model", "ro.hardware.chipname", "ro.board.platform"] {
                if let Some(v) = android_prop(key) {
                    if !v.is_empty() {
                        let manuf = android_prop("ro.soc.manufacturer").unwrap_or_default();
                        return Some(if manuf.is_empty() { v } else { format!("{manuf} {v}") });
                    }
                }
            }
        }
        let info = fs::read_to_string("/proc/cpuinfo").ok()?;
        info.lines()
            .find(|l| l.starts_with("Hardware") || l.starts_with("model name"))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
    }

    #[cfg(target_os = "android")]
    fn android_prop(key: &str) -> Option<String> {
        let k = std::ffi::CString::new(key).ok()?;
        let mut buf = [0u8; 92]; // PROP_VALUE_MAX
        let n = unsafe { libc::__system_property_get(k.as_ptr(), buf.as_mut_ptr() as *mut libc::c_char) };
        if n <= 0 {
            return None;
        }
        Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
    }

    /// CPUs in this process's affinity mask.
    fn allowed_cpus() -> Option<Vec<usize>> {
        // SAFETY: cpu_set_t is plain data; sched_getaffinity fills it for this process.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return None;
            }
            Some((0..libc::CPU_SETSIZE as usize).filter(|&i| libc::CPU_ISSET(i, &set)).collect())
        }
    }

    pub fn detect(n_logical: usize) -> Option<CpuTopology> {
        let possible = fs::read_to_string("/sys/devices/system/cpu/possible").ok()?;
        let mut ids = parse_range(&possible);
        // only the CPUs this process may run on (taskset, cpusets, container limits):
        // otherwise threads would be pinned to, and counted for, CPUs it cannot use
        if let Some(allowed) = allowed_cpus() {
            ids.retain(|i| allowed.contains(i));
        }
        if ids.is_empty() {
            return None;
        }
        // SMT siblings share one core's SIMD units: count each physical core once
        let ids = one_per_core(&ids, |id| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list")).map(|s| parse_range(&s)).ok()
        });
        let mut cores = Vec::new();
        for id in ids {
            let base = format!("/sys/devices/system/cpu/cpu{id}");
            let freq = read_u64(&format!("{base}/cpufreq/cpuinfo_max_freq")).unwrap_or(0);
            let cap = read_u64(&format!("{base}/cpu_capacity")).map(|c| c as u32);
            let uarch = read_u64(&format!("{base}/regs/identification/midr_el1")).and_then(uarch_from_midr);
            cores.push((id, freq, cap, uarch));
        }
        Some(CpuTopology::from_cores(soc_name(), n_logical, &cores))
    }
}

#[cfg(any(target_os = "ios", target_os = "macos"))]
mod apple {
    use super::*;

    fn sysctl_u32(name: &str) -> Option<u32> {
        let c = std::ffi::CString::new(name).ok()?;
        let mut v: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        let r = unsafe { libc::sysctlbyname(c.as_ptr(), &mut v as *mut u32 as *mut libc::c_void, &mut len, std::ptr::null_mut(), 0) };
        (r == 0).then_some(v)
    }

    fn sysctl_str(name: &str) -> Option<String> {
        let c = std::ffi::CString::new(name).ok()?;
        let mut buf = [0u8; 128];
        let mut len = buf.len();
        let r = unsafe { libc::sysctlbyname(c.as_ptr(), buf.as_mut_ptr() as *mut libc::c_void, &mut len, std::ptr::null_mut(), 0) };
        if r != 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&buf[..len]).trim_end_matches('\0').to_string();
        Some(s)
    }

    pub fn detect(n_logical: usize) -> Option<CpuTopology> {
        let p = sysctl_u32("hw.perflevel0.physicalcpu")? as usize;
        let e = sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
        let soc = sysctl_str("machdep.cpu.brand_string").or_else(|| sysctl_str("hw.machine"));
        let mut clusters = vec![Cluster {
            kind: CoreKind::Performance,
            cores: (0..p).collect(),
            max_freq_khz: 0,
            capacity: None,
            uarch: Some("Apple P-core"),
        }];
        if e > 0 {
            clusters.push(Cluster {
                kind: CoreKind::Efficiency,
                cores: (p..p + e).collect(),
                max_freq_khz: 0,
                capacity: None,
                uarch: Some("Apple E-core"),
            });
        }
        Some(CpuTopology { soc, n_logical, clusters })
    }
}

#[cfg(windows)]
mod windows {
    use super::*;
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    /// CPU brand string from CPUID (e.g. "13th Gen Intel(R) Core(TM) i5-1345U").
    fn brand() -> Option<String> {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            #[allow(unused_unsafe)]
            // SAFETY: CPUID is available on every x86_64 CPU.
            let words: Vec<u32> = unsafe {
                if __cpuid(0x8000_0000).eax < 0x8000_0004 {
                    return None;
                }
                (0x8000_0002u32..=0x8000_0004)
                    .flat_map(|l| {
                        let r = __cpuid(l);
                        [r.eax, r.ebx, r.ecx, r.edx]
                    })
                    .collect()
            };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let s = String::from_utf8_lossy(&bytes).trim_matches(char::from(0)).trim().to_string();
            return (!s.is_empty()).then_some(s);
        }
        #[allow(unreachable_code)]
        None
    }

    /// Physical cores and their efficiency class (Intel hybrid CPUs: P-cores have the
    /// higher class). One logical CPU per physical core is listed, so SMT siblings are not
    /// counted as cores.
    pub fn detect(n_logical: usize) -> Option<CpuTopology> {
        let groups = processor_groups();
        let mut len: u32 = 0;
        // SAFETY: the first call only reports the buffer size.
        unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len) };
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: the buffer holds `len` bytes, 8-byte aligned.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                &mut len,
            )
        };
        if ok == 0 {
            return None;
        }
        let base = buf.as_ptr() as *const u8;
        let len = len as usize;
        let mut cores: Vec<(u8, usize)> = Vec::new();
        let mut off = 0usize;
        // records are back to back, each `Size` bytes long, usually shorter than the union
        // struct: walk by the header and copy each record into a zeroed struct
        while off + 8 <= len {
            // SAFETY: the 8-byte header (Relationship, Size) lies within the buffer.
            let (rel, size) = unsafe {
                (std::ptr::read_unaligned(base.add(off) as *const i32), std::ptr::read_unaligned(base.add(off + 4) as *const u32) as usize)
            };
            if size < 8 || off + size > len {
                break;
            }
            if rel == RelationProcessorCore {
                // SAFETY: copies at most the record's own bytes into a zeroed struct.
                let info: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = unsafe {
                    let mut info: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = std::mem::zeroed();
                    let n = size.min(std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>());
                    std::ptr::copy_nonoverlapping(base.add(off), &mut info as *mut _ as *mut u8, n);
                    info
                };
                // SAFETY: the processor variant is the one filled for RelationProcessorCore.
                let p = unsafe { info.Anonymous.Processor };
                let gm = p.GroupMask[0];
                // one logical CPU per core, numbered across groups (group g starts after
                // the CPUs of the groups before it)
                if gm.Mask != 0 {
                    let first: usize = groups.iter().take(gm.Group as usize).sum();
                    cores.push((p.EfficiencyClass, first + gm.Mask.trailing_zeros() as usize));
                }
            }
            off += size;
        }
        if cores.is_empty() {
            return None;
        }
        let top = cores.iter().map(|c| c.0).max().unwrap_or(0);
        let hybrid = cores.iter().any(|c| c.0 != top);
        let ids = |p: bool| -> Vec<usize> { cores.iter().filter(|c| (c.0 == top) == p).map(|c| c.1).collect() };
        let mut clusters = vec![Cluster {
            kind: CoreKind::Performance,
            cores: ids(true),
            max_freq_khz: 0,
            capacity: None,
            uarch: Some(if hybrid { "P-core" } else { "core" }),
        }];
        if hybrid {
            // Intel E-cores (Gracemont, Crestmont, Skymont) are full out-of-order cores and
            // help with both prompt compute and memory bandwidth: they count as cores here.
            clusters.push(Cluster {
                kind: CoreKind::Performance,
                cores: ids(false),
                max_freq_khz: 0,
                capacity: None,
                uarch: Some("E-core"),
            });
        }
        Some(CpuTopology { soc: brand(), n_logical, clusters })
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    #[test]
    fn every_core_is_found() {
        let n_logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let t = super::windows::detect(n_logical).expect("Windows topology");
        let cores: usize = t.clusters.iter().map(|c| c.cores.len()).sum();
        // each physical core runs at most two logical CPUs (SMT)
        assert!(cores * 2 >= n_logical && cores <= n_logical, "{cores} cores for {n_logical} logical CPUs: {t}");
    }
}

/// Restrict the calling thread to the given logical cores (Linux/Android only).
/// Returns `false` when unsupported or refused by the OS.
pub fn pin_current_thread(cores: &[usize]) -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        if cores.is_empty() {
            return false;
        }
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cores {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = cores;
        false
    }
}

/// Ask the scheduler to treat the calling thread as latency-critical
/// (QoS USER_INTERACTIVE on Apple platforms, which keeps it on P-cores).
pub fn boost_current_thread() {
    #[cfg(any(target_os = "ios", target_os = "macos"))]
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_spread_over_processor_groups_by_size() {
        // two 64-CPU groups, 128 threads: 64 each
        let g: Vec<usize> = (0..128).map(|t| group_for(t, 128, &[64, 64])).collect();
        assert_eq!(g.iter().filter(|&&x| x == 0).count(), 64);
        assert!(g.windows(2).all(|w| w[0] <= w[1]));
        // unequal groups (e.g. 72 + 48), fewer threads than CPUs
        let g: Vec<usize> = (0..10).map(|t| group_for(t, 10, &[72, 48])).collect();
        assert_eq!(g.iter().filter(|&&x| x == 0).count(), 6);
        assert_eq!(group_for(0, 1, &[8]), 0);
    }

    #[test]
    fn smt_siblings_count_once() {
        // typical cloud VM: 8 vCPUs, 4 cores, siblings (0,1) (2,3) ...
        let pairs = |id: usize| Some(vec![id & !1, id | 1]);
        assert_eq!(one_per_core(&[0, 1, 2, 3, 4, 5, 6, 7], pairs), vec![0, 2, 4, 6]);
        // bare-metal numbering: siblings (0,4) (1,5) ...
        assert_eq!(one_per_core(&[0, 1, 2, 3, 4, 5, 6, 7], |id| Some(vec![id % 4, id % 4 + 4])), vec![0, 1, 2, 3]);
        // affinity mask leaves only the second sibling of a core
        assert_eq!(one_per_core(&[1, 2, 3], pairs), vec![1, 2]);
        assert_eq!(one_per_core(&[0, 1], |_| None), vec![0, 1]);
    }

    #[test]
    fn classify_snapdragon_8_gen3() {
        let a720 = Some("Cortex-A720");
        let cores = [
            (0, 2265600, Some(325), Some("Cortex-A520")),
            (1, 2265600, Some(325), Some("Cortex-A520")),
            (2, 3148800, Some(870), a720),
            (3, 3148800, Some(870), a720),
            (4, 3148800, Some(870), a720),
            (5, 2956800, Some(830), a720),
            (6, 2956800, Some(830), a720),
            (7, 3302400, Some(1024), Some("Cortex-X4")),
        ];
        let t = CpuTopology::from_cores(None, 8, &cores);
        assert_eq!(t.performance_cores(), vec![7, 2, 3, 4, 5, 6]);
        assert_eq!(t.clusters[0].kind, CoreKind::Prime);
        assert_eq!(t.recommended_threads(), 6);
    }

    #[test]
    fn classify_snapdragon_8_elite_all_big() {
        let cores: Vec<_> = (0..8)
            .map(|i| if i < 6 { (i, 3532800, None, Some("Qualcomm Oryon")) } else { (i, 4320000, None, Some("Qualcomm Oryon")) })
            .collect();
        let t = CpuTopology::from_cores(None, 8, &cores);
        assert_eq!(t.performance_cores().len(), 8);
        assert_eq!(t.performance_cores()[0], 6);
    }

    #[test]
    fn classify_tensor_g4() {
        let mut cores = Vec::new();
        for i in 0..4 {
            cores.push((i, 1950000, None, Some("Cortex-A520")));
        }
        for i in 4..7 {
            cores.push((i, 2600000, None, Some("Cortex-A720")));
        }
        cores.push((7, 3100000, None, Some("Cortex-X4")));
        let t = CpuTopology::from_cores(None, 8, &cores);
        assert_eq!(t.performance_cores(), vec![7, 4, 5, 6]);
    }

    #[test]
    fn midr_decode() {
        assert_eq!(uarch_from_midr(0x410fd820), Some("Cortex-X4"));
        assert_eq!(uarch_from_midr(0x511f0011), Some("Qualcomm Oryon"));
    }
}
