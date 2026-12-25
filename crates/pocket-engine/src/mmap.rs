use std::fs::File;
use std::io;
use std::ops::Deref;

/// Cross-platform zero-copy read-only memory map (Windows `MapViewOfFile`, Unix `mmap`).
pub struct Mmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: winapi::um::winnt::HANDLE,
}

// SAFETY: Read-only memory mapping is safe to share across worker threads.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn map_read_only(file: &File) -> io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
                #[cfg(windows)]
                mapping_handle: std::ptr::null_mut(),
            });
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use winapi::um::handleapi::CloseHandle;
            use winapi::um::memoryapi::{CreateFileMappingW, MapViewOfFile, FILE_MAP_READ};
            use winapi::um::winnt::PAGE_READONLY;

            let handle = file.as_raw_handle() as winapi::um::winnt::HANDLE;
            let mapping = unsafe {
                CreateFileMappingW(
                    handle,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
            if ptr.is_null() {
                let err = io::Error::last_os_error();
                unsafe { CloseHandle(mapping) };
                return Err(err);
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
                mapping_handle: mapping,
            })
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = file.as_raw_fd();
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
    }

    pub fn advise_willneed(&self) {
        #[cfg(unix)]
        if self.len > 0 {
            unsafe {
                #[cfg(any(target_os = "linux", target_os = "android"))]
                {
                    // Request 2MB Transparent Hugepages (512x fewer TLB/EPT misses on multi-GB models!)
                    const MADV_HUGEPAGE: libc::c_int = 14;
                    libc::madvise(self.ptr as *mut libc::c_void, self.len, MADV_HUGEPAGE);
                }
                // IMPORTANT: Do NOT set MADV_SEQUENTIAL on multi-GB models!
                // Transformer decode scans layers 0..L cyclically on every token. Under Linux/Android
                // MGLRU, MADV_SEQUENTIAL aggressively deactivates pages behind the cursor, causing
                // Belady-anomaly page-cache thrashing to flash when active weights approach MemAvailable.
                // Keep MADV_NORMAL so active layer weights remain resident in LPDDR5X page cache, and
                // only bulk-readahead small models (<= 512 MB).
                if self.len <= 512 * 1024 * 1024 {
                    libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_WILLNEED);
                }
            }
        }
    }

    /// Issue `MADV_RANDOM` on a byte sub-range to disable kernel sequential readahead
    /// (prevents sparse MoE expert / vocab lookups from reading unselected neighbors into RAM).
    pub fn advise_random_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        if len > 0 && offset < self.len {
            let clamped_len = len.min(self.len - offset);
            unsafe {
                let ps = (libc::sysconf(libc::_SC_PAGESIZE) as usize).max(4096);
                let aligned_off = offset & !(ps - 1);
                let end = (offset + clamped_len).min(self.len);
                let aligned_len = end.saturating_sub(aligned_off);
                if aligned_len > 0 {
                    libc::madvise(
                        self.ptr.add(aligned_off) as *mut libc::c_void,
                        aligned_len,
                        libc::MADV_RANDOM,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
        }
    }

    /// Issue `MADV_WILLNEED` on a specific hot byte sub-range (e.g. dense attention / LM head).
    pub fn advise_willneed_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        if len > 0 && offset < self.len {
            let clamped_len = len.min(self.len - offset);
            unsafe {
                let ps = (libc::sysconf(libc::_SC_PAGESIZE) as usize).max(4096);
                let aligned_off = offset & !(ps - 1);
                let end = (offset + clamped_len).min(self.len);
                let aligned_len = end.saturating_sub(aligned_off);
                if aligned_len > 0 {
                    libc::madvise(
                        self.ptr.add(aligned_off) as *mut libc::c_void,
                        aligned_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for Mmap {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        #[cfg(windows)]
        unsafe {
            winapi::um::memoryapi::UnmapViewOfFile(self.ptr as *const _);
            if !self.mapping_handle.is_null() {
                winapi::um::handleapi::CloseHandle(self.mapping_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}
