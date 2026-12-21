//! The few operating-system calls behind layer and expert streaming: memory hints for the
//! mapped model file, the machine's free RAM, page-aligned buffers and unbuffered ("direct")
//! file reads that bypass the OS file cache.
//!
//! Linux/Android use `madvise` and `O_DIRECT`, macOS `madvise` and `F_NOCACHE`, Windows
//! `PrefetchVirtualMemory`/`VirtualUnlock` and `FILE_FLAG_NO_BUFFERING`.

use std::fs::File;
use std::io;
use std::path::Path;

/// Alignment of direct reads (offset, length and buffer): the sector size of every NVMe
/// drive and the page size of the platforms RIE runs on.
pub const IO_ALIGN: usize = 4096;

/// Memory hint for a range of the mapped model file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    /// Start reading these pages from storage now.
    WillNeed,
    /// Drop these pages from the process (they are re-read from the file when touched).
    DontNeed,
}

/// Apply `advice` to `[ptr, ptr + len)` of a read-only file mapping. Best effort: errors
/// are ignored, and platforms without such calls do nothing.
pub fn advise(ptr: *const u8, len: usize, advice: Advice) {
    if len == 0 {
        return;
    }
    let start = ptr as usize & !(IO_ALIGN - 1);
    let end = ptr as usize + len;
    #[cfg(unix)]
    {
        let adv = match advice {
            Advice::WillNeed => libc::MADV_WILLNEED,
            Advice::DontNeed => libc::MADV_DONTNEED,
        };
        // SAFETY: the range lies within (page-rounded) mapped memory owned by the model.
        unsafe {
            libc::madvise(start as *mut libc::c_void, end - start, adv);
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, VirtualUnlock, WIN32_MEMORY_RANGE_ENTRY};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: as above; both calls only change residency, never the contents.
        unsafe {
            match advice {
                Advice::WillNeed => {
                    let entry = WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: start as *mut core::ffi::c_void, NumberOfBytes: end - start };
                    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
                }
                // On pages that are not locked, VirtualUnlock removes them from the working
                // set (and reports ERROR_NOT_LOCKED): they move to the standby list, so the
                // OS can reuse the memory, and a later touch re-reads them.
                Advice::DontNeed => {
                    VirtualUnlock(start as *const core::ffi::c_void, end - start);
                }
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = (start, end, advice);
}

/// Physical memory of the machine, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct MemInfo {
    pub total: u64,
    /// Memory that can be used without swapping (Linux `MemAvailable`, Windows
    /// `ullAvailPhys`, an estimate on macOS).
    pub available: u64,
}

pub fn mem_info() -> Option<MemInfo> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |name: &str| -> Option<u64> {
            let line = text.lines().find(|l| l.starts_with(name))?;
            Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
        };
        let total = field("MemTotal:")?;
        let available = field("MemAvailable:").or_else(|| field("MemFree:"))?;
        Some(MemInfo { total, available })
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain out-parameter with its size set.
        unsafe {
            let mut s: MEMORYSTATUSEX = std::mem::zeroed();
            s.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut s) == 0 {
                return None;
            }
            Some(MemInfo { total: s.ullTotalPhys, available: s.ullAvailPhys })
        }
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut total: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: sysctlbyname with a correctly sized out-buffer.
        let ok = unsafe {
            libc::sysctlbyname(c"hw.memsize".as_ptr(), &mut total as *mut u64 as *mut libc::c_void, &mut len, std::ptr::null_mut(), 0) == 0
        };
        // macOS keeps most "free" memory as file cache; half of the RAM is a safe estimate
        ok.then_some(MemInfo { total, available: total / 2 })
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", windows, target_os = "macos", target_os = "ios")))]
    None
}

/// A heap buffer aligned to [`IO_ALIGN`], as direct reads require.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain owned memory.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// A zeroed buffer of `len` bytes (rounded up to a multiple of [`IO_ALIGN`]).
    pub fn new(len: usize) -> Self {
        let len = len.div_ceil(IO_ALIGN).max(1) * IO_ALIGN;
        let layout = std::alloc::Layout::from_size_align(len, IO_ALIGN).expect("aligned layout");
        // SAFETY: non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        AlignedBuf { ptr, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, IO_ALIGN).unwrap()) }
    }
}

/// A read-only file opened for unbuffered reads when the file system allows it.
pub struct DirectFile {
    file: File,
    /// Reads bypass the OS file cache (aligned offsets, lengths and buffers required).
    pub direct: bool,
}

impl DirectFile {
    /// Open `path` for direct reads, or for ordinary cached reads when the file system
    /// refuses them (tmpfs, some network shares).
    pub fn open(path: &Path) -> io::Result<Self> {
        match Self::open_direct(path) {
            Ok(file) => {
                let f = DirectFile { file, direct: true };
                // probe: some file systems accept the flag but fail the first read
                let probe = AlignedBuf::new(IO_ALIGN);
                // SAFETY: the buffer outlives the call.
                match unsafe { f.read_raw(0, probe.as_mut_ptr(), IO_ALIGN) } {
                    Ok(_) => Ok(f),
                    Err(_) => Ok(DirectFile { file: File::open(path)?, direct: false }),
                }
            }
            Err(_) => Ok(DirectFile { file: File::open(path)?, direct: false }),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path)
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::unix::io::AsRawFd;
        let f = File::open(path)?;
        // SAFETY: valid descriptor.
        if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(f)
    }

    #[cfg(windows)]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
        std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios", windows)))]
    fn open_direct(_path: &Path) -> io::Result<File> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "no direct reads on this platform"))
    }

    /// Read `len` bytes at `offset` into `dst`, which must stay valid for the call. For a
    /// direct file `offset`, `len` and `dst` must be [`IO_ALIGN`]-aligned. Returns the
    /// bytes read (short only at the end of the file).
    ///
    /// # Safety
    /// `dst` must be valid for `len` writable bytes.
    pub unsafe fn read_raw(&self, offset: u64, dst: *mut u8, len: usize) -> io::Result<usize> {
        let mut done = 0usize;
        while done < len {
            let n = self.read_at(offset + done as u64, std::slice::from_raw_parts_mut(dst.add(done), len - done))?;
            if n == 0 {
                break;
            }
            done += n;
            if self.direct && done % IO_ALIGN != 0 {
                // a short direct read ends at the end of the file
                break;
            }
        }
        Ok(done)
    }

    #[cfg(unix)]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::unix::fs::FileExt;
        self.file.read_at(buf, offset)
    }

    #[cfg(windows)]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::windows::fs::FileExt;
        // seek_read on a handle shared by several threads: each call carries its own offset
        self.file.seek_read(buf, offset)
    }

    #[cfg(not(any(unix, windows)))]
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "positioned reads"))
    }
}

/// The aligned superset `[start, end)` of a byte range, as a direct read must request it.
pub fn aligned_span(offset: u64, len: u64) -> (u64, u64) {
    let a = IO_ALIGN as u64;
    let start = offset / a * a;
    let end = (offset + len).div_ceil(a) * a;
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_span_covers_the_range() {
        assert_eq!(aligned_span(0, 1), (0, 4096));
        assert_eq!(aligned_span(4095, 2), (0, 8192));
        assert_eq!(aligned_span(8192, 4096), (8192, 12288));
        assert_eq!(aligned_span(10_000, 100), (8192, 12288));
    }

    #[test]
    fn direct_or_cached_reads_return_the_file_bytes() {
        let path = std::env::temp_dir().join(format!("rie-sysio-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..20_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let f = DirectFile::open(&path).unwrap();
        let (s, e) = aligned_span(5000, 9000);
        let buf = AlignedBuf::new((e - s) as usize);
        let n = unsafe { f.read_raw(s, buf.as_mut_ptr(), (e - s) as usize) }.unwrap();
        assert_eq!(n, (e - s) as usize);
        let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().add((5000 - s) as usize), 9000) };
        assert_eq!(got, &data[5000..14_000]);
        // a span past the end of the file comes back short
        let (s, e) = aligned_span(18_000, 2000);
        let buf = AlignedBuf::new((e - s) as usize);
        let n = unsafe { f.read_raw(s, buf.as_mut_ptr(), (e - s) as usize) }.unwrap();
        assert_eq!(n, data.len() - s as usize, "direct = {}", f.direct);
        let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().add((18_000 - s) as usize), 2000) };
        assert_eq!(got, &data[18_000..]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mem_info_is_plausible() {
        if let Some(m) = mem_info() {
            assert!(m.total > 0 && m.available <= m.total);
        }
    }
}
