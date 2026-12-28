use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

#[cfg(target_os = "android")]
use std::cell::Cell;
#[cfg(target_os = "android")]
use std::sync::atomic::AtomicI32;

/// Cache-line padded atomic wrapper to eliminate false sharing across worker cores.
#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

type TaskTrampoline = unsafe fn(*const (), usize, usize);

struct JobSlot {
    trampoline: UnsafeCell<Option<TaskTrampoline>>,
    ctx: UnsafeCell<*const ()>,
    active_threads: AtomicUsize,
}

// Safety: `JobSlot` is written strictly by the single caller holding `run_lock` before
// incrementing `generation` with Release ordering, and read by workers only after
// observing the new `generation` with Acquire ordering, before signaling completion.
unsafe impl Sync for JobSlot {}

struct SpinPool {
    max_threads: usize,
    active_limit: AtomicUsize,
    generation: AlignedAtomicU64,
    done_workers: AlignedAtomicUsize,
    sleeping_mask: AlignedAtomicU64,
    job: JobSlot,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
    run_lock: Mutex<()>,
    #[cfg(target_os = "android")]
    sorted_cpus: Vec<usize>,
    #[cfg(target_os = "android")]
    worker_tids: Vec<AtomicI32>,
    #[cfg(target_os = "android")]
    adpf: Mutex<AdpfState>,
}

#[cfg(target_os = "android")]
mod adpf_ffi {
    use std::ffi::c_void;

    pub type APerformanceHintManager = c_void;
    pub type APerformanceHintSession = c_void;

    pub type FnGetManager = unsafe extern "C" fn() -> *mut APerformanceHintManager;
    pub type FnCreateSession = unsafe extern "C" fn(
        *mut APerformanceHintManager,
        *const i32,
        usize,
        i64,
    ) -> *mut APerformanceHintSession;
    pub type FnReportDuration =
        unsafe extern "C" fn(*mut APerformanceHintSession, i64) -> i32;
    pub type FnSetThreads =
        unsafe extern "C" fn(*mut APerformanceHintSession, *const i32, usize) -> i32;
    pub type FnSetPreferPowerEff =
        unsafe extern "C" fn(*mut APerformanceHintSession, bool) -> i32;
    pub type FnCloseSession = unsafe extern "C" fn(*mut APerformanceHintSession);

    pub struct AdpfApi {
        pub get_manager: FnGetManager,
        pub create_session: FnCreateSession,
        pub report_duration: FnReportDuration,
        pub set_threads: Option<FnSetThreads>,
        pub set_prefer_power_eff: Option<FnSetPreferPowerEff>,
        pub close_session: FnCloseSession,
    }

    // Safety: function pointers resolved from process-global `libandroid.so` are immutable.
    unsafe impl Send for AdpfApi {}
    unsafe impl Sync for AdpfApi {}

    impl AdpfApi {
        pub fn load() -> Option<Self> {
            unsafe {
                let lib = libc::dlopen(
                    b"libandroid.so\0".as_ptr() as *const libc::c_char,
                    libc::RTLD_LAZY | libc::RTLD_LOCAL,
                );
                if lib.is_null() {
                    return None;
                }
                let sym = |name: &[u8]| -> *mut c_void {
                    libc::dlsym(lib, name.as_ptr() as *const libc::c_char)
                };
                let gm = sym(b"APerformanceHint_getManager\0");
                let cs = sym(b"APerformanceHint_createSession\0");
                let rd = sym(b"APerformanceHint_reportActualWorkDuration\0");
                let cl = sym(b"APerformanceHint_closeSession\0");
                if gm.is_null() || cs.is_null() || rd.is_null() || cl.is_null() {
                    return None;
                }
                let st = sym(b"APerformanceHint_setThreads\0");
                let pe = sym(b"APerformanceHint_setPreferPowerEfficiency\0");
                Some(Self {
                    get_manager: std::mem::transmute(gm),
                    create_session: std::mem::transmute(cs),
                    report_duration: std::mem::transmute(rd),
                    set_threads: if st.is_null() { None } else { Some(std::mem::transmute(st)) },
                    set_prefer_power_eff: if pe.is_null() { None } else { Some(std::mem::transmute(pe)) },
                    close_session: std::mem::transmute(cl),
                })
            }
        }
    }
}

#[cfg(target_os = "android")]
struct AdpfState {
    probed: bool,
    api: Option<adpf_ffi::AdpfApi>,
    manager: *mut adpf_ffi::APerformanceHintManager,
    session: *mut adpf_ffi::APerformanceHintSession,
    bound_tids: Vec<i32>,
}

#[cfg(target_os = "android")]
unsafe impl Send for AdpfState {}

#[cfg(target_os = "android")]
impl AdpfState {
    fn new() -> Self {
        Self {
            probed: false,
            api: None,
            manager: std::ptr::null_mut(),
            session: std::ptr::null_mut(),
            bound_tids: Vec::new(),
        }
    }

    fn ensure_session(&mut self, tids: &[i32]) {
        if std::env::var("POCKET_NO_ADPF").ok().as_deref() == Some("1") {
            return;
        }
        if tids.is_empty() {
            return;
        }
        if !self.probed {
            self.probed = true;
            if let Some(api) = adpf_ffi::AdpfApi::load() {
                let mgr = unsafe { (api.get_manager)() };
                if !mgr.is_null() {
                    self.manager = mgr;
                    self.api = Some(api);
                }
            }
        }
        let Some(api) = self.api.as_ref() else { return };
        if self.manager.is_null() {
            return;
        }
        if !self.session.is_null() && self.bound_tids == tids {
            return;
        }
        // Target 10ms per work period: tells Android PowerHAL that 30-150ms LLM steps are
        // compute-bound and need sustained prime+big core clocks rather than power-saving downclocking.
        const TARGET_NS: i64 = 10_000_000;
        if !self.session.is_null() {
            if let Some(set_threads) = api.set_threads {
                let rc = unsafe { set_threads(self.session, tids.as_ptr(), tids.len()) };
                if rc == 0 {
                    self.bound_tids.clear();
                    self.bound_tids.extend_from_slice(tids);
                    return;
                }
            }
            unsafe { (api.close_session)(self.session) };
            self.session = std::ptr::null_mut();
        }
        let sess = unsafe { (api.create_session)(self.manager, tids.as_ptr(), tids.len(), TARGET_NS) };
        if !sess.is_null() {
            if let Some(set_pe) = api.set_prefer_power_eff {
                unsafe { let _ = set_pe(sess, false); }
            }
            self.session = sess;
            self.bound_tids.clear();
            self.bound_tids.extend_from_slice(tids);
        }
    }

    fn report(&mut self, actual_ns: i64, tids: &[i32]) {
        if actual_ns <= 0 {
            return;
        }
        self.ensure_session(tids);
        if let (Some(api), false) = (self.api.as_ref(), self.session.is_null()) {
            // Clamp reported duration to a reasonable range (1ms..500ms) for stable ADPF PID control.
            let clamped = actual_ns.clamp(1_000_000, 500_000_000);
            unsafe {
                let _ = (api.report_duration)(self.session, clamped);
            }
        }
    }
}

#[cfg(target_os = "android")]
#[inline]
fn current_linux_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

#[cfg(target_os = "android")]
thread_local! {
    static CALLER_PINNED: Cell<bool> = const { Cell::new(false) };
}

// Short fast spin (~100µs on mobile big cores) keeps barrier wakeups at ~40ns without burning
// thermal/CFS quota across single-threaded Attention/Conv gaps, then parks cleanly when idle.
const FAST_SPIN_ITERS: u32 = 30_000;
const YIELD_ITERS: u32 = 64;

#[cfg(target_os = "android")]
fn detect_big_cluster_cpus() -> Vec<usize> {
    if let Ok(raw) = std::env::var("POCKET_CPUS") {
        let custom: Vec<usize> = raw
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect();
        if !custom.is_empty() {
            return custom;
        }
    }
    let mut pairs: Vec<(u64, usize)> = Vec::new();
    for cpu in 0..32usize {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        if let Ok(s) = std::fs::read_to_string(&p) {
            let freq = s.trim().parse::<u64>().unwrap_or(0);
            pairs.push((freq, cpu));
        }
    }
    let max_f = pairs.iter().map(|&(f, _)| f).max().unwrap_or(0);
    pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let big: Vec<(u64, usize)> = pairs
        .iter()
        .copied()
        .filter(|&(f, _)| max_f == 0 || f * 100 >= max_f * 75)
        .collect();

    // All-big Prime+Perf SoCs (e.g. Snapdragon 8 Elite: 2x 4.32 GHz Prime + 6x 3.53 GHz Perf,
    // zero efficiency cores): every core is >= 75% of max_freq. Pinning spin-wait workers onto
    // the 2x Prime cluster trips OEM non-game power clamps (e.g. RedMagic 1.0 GHz cap at 29°C),
    // whereas staying on the uniform Performance cluster avoids power-budget clamping and keeps
    // Prime cores free for Android UI/OS. Opt into Prime cores with `POCKET_INCLUDE_PRIME=1`.
    let include_prime = std::env::var("POCKET_INCLUDE_PRIME").ok().as_deref() == Some("1");
    if !include_prime && big.len() == pairs.len() && pairs.len() >= 8 && max_f > 0 {
        let prime_count = big.iter().filter(|&&(f, _)| f == max_f).count();
        let perf: Vec<usize> = big
            .iter()
            .filter(|&&(f, _)| f < max_f)
            .map(|&(_, c)| c)
            .collect();
        if prime_count <= 2 && perf.len() >= 4 {
            return perf;
        }
    }

    if big.len() >= 2 {
        big.into_iter().map(|(_, c)| c).collect()
    } else {
        pairs.into_iter().map(|(_, cpu)| cpu).collect()
    }
}

#[cfg(target_os = "android")]
fn pin_current_thread_to_cpus(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut set);
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

impl SpinPool {
    fn new(max_threads: usize) -> &'static Self {
        let max_threads = max_threads.clamp(1, 63);
        #[cfg(target_os = "android")]
        let sorted_cpus = detect_big_cluster_cpus();

        #[cfg(target_os = "android")]
        let worker_tids: Vec<AtomicI32> = (0..max_threads).map(|_| AtomicI32::new(0)).collect();

        let pool: &'static Self = Box::leak(Box::new(Self {
            max_threads,
            active_limit: AtomicUsize::new(max_threads),
            generation: AlignedAtomicU64(AtomicU64::new(0)),
            done_workers: AlignedAtomicUsize(AtomicUsize::new(0)),
            sleeping_mask: AlignedAtomicU64(AtomicU64::new(0)),
            job: JobSlot {
                trampoline: UnsafeCell::new(None),
                ctx: UnsafeCell::new(std::ptr::null()),
                active_threads: AtomicUsize::new(1),
            },
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            run_lock: Mutex::new(()),
            #[cfg(target_os = "android")]
            sorted_cpus,
            #[cfg(target_os = "android")]
            worker_tids,
            #[cfg(target_os = "android")]
            adpf: Mutex::new(AdpfState::new()),
        }));

        for tid in 1..max_threads {
            let _ = thread::Builder::new()
                .name(format!("pocket-w{tid}"))
                .spawn(move || {
                    #[cfg(target_os = "android")]
                    {
                        pool.worker_tids[tid].store(current_linux_tid(), Ordering::Relaxed);
                        if !pool.sorted_cpus.is_empty() {
                            pin_current_thread_to_cpus(&pool.sorted_cpus);
                        }
                        unsafe {
                            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -4);
                        }
                    }
                    pool.worker_loop(tid);
                });
        }

        pool
    }

    fn worker_loop(&self, tid: usize) {
        let my_bit = 1u64 << tid;
        let mut last_gen = 0u64;
        loop {
            // Fast path: spin-wait with Acquire load for next generation (~40ns wakeup!)
            let mut spins = 0u32;
            let mut yields = 0u32;
            let cur_gen = loop {
                let g = self.generation.0.load(Ordering::Acquire);
                if g != last_gen {
                    break g;
                }
                if spins < FAST_SPIN_ITERS {
                    spins += 1;
                    core::hint::spin_loop();
                } else if yields < YIELD_ITERS {
                    yields += 1;
                    thread::yield_now();
                } else {
                    self.sleeping_mask.0.fetch_or(my_bit, Ordering::SeqCst);
                    let mut guard = self.wake_mu.lock().unwrap();
                    while self.generation.0.load(Ordering::SeqCst) == last_gen {
                        guard = self.wake_cv.wait(guard).unwrap();
                    }
                    drop(guard);
                    self.sleeping_mask.0.fetch_and(!my_bit, Ordering::AcqRel);
                    break self.generation.0.load(Ordering::Acquire);
                }
            };
            last_gen = cur_gen;

            let active = self.job.active_threads.load(Ordering::Acquire);
            if tid < active {
                unsafe {
                    if let Some(tramp) = *self.job.trampoline.get() {
                        let ctx = *self.job.ctx.get();
                        tramp(ctx, tid, active);
                    }
                }
                self.done_workers.0.fetch_add(1, Ordering::Release);
            }
        }
    }

    #[inline]
    fn ensure_caller_pinned(&self) {
        #[cfg(target_os = "android")]
        {
            CALLER_PINNED.with(|flag| {
                if !flag.get() {
                    if !self.sorted_cpus.is_empty() {
                        pin_current_thread_to_cpus(&self.sorted_cpus);
                    }
                    unsafe {
                        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -4);
                    }
                    flag.set(true);
                }
            });
            self.worker_tids[0].store(current_linux_tid(), Ordering::Relaxed);
        }
    }

    #[inline]
    fn set_active_threads(&self, n: usize) -> usize {
        let clamped = n.clamp(1, self.max_threads);
        self.active_limit.store(clamped, Ordering::Relaxed);
        self.ensure_caller_pinned();
        clamped
    }

    #[cfg(target_os = "android")]
    fn report_work_duration(&self, actual_ns: i64) {
        let active = self.current_threads().clamp(1, self.max_threads);
        let mut tids = Vec::with_capacity(active);
        let main_tid = current_linux_tid();
        if main_tid > 0 {
            tids.push(main_tid);
        }
        for i in 1..active {
            let t = self.worker_tids[i].load(Ordering::Relaxed);
            if t > 0 && t != main_tid {
                tids.push(t);
            }
        }
        if let Ok(mut adpf) = self.adpf.try_lock() {
            adpf.report(actual_ns, &tids);
        }
    }

    #[inline]
    fn current_threads(&self) -> usize {
        self.active_limit.load(Ordering::Relaxed)
    }

    #[inline]
    fn execute<F>(&self, n_threads: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.ensure_caller_pinned();
        let active = n_threads.clamp(1, self.max_threads);
        if active <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn call_trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            active: usize,
        ) {
            let func = &*(ctx as *const F);
            func(tid, active);
        }

        let _guard = self.run_lock.lock().unwrap();
        self.done_workers.0.store(0, Ordering::Relaxed);
        self.job.active_threads.store(active, Ordering::Relaxed);
        unsafe {
            *self.job.trampoline.get() = Some(call_trampoline::<F>);
            *self.job.ctx.get() = (f as *const F) as *const ();
        }

        // Publish job to all spinning workers with SeqCst ordering (prevents ARM64 store-load
        // reordering against `sleeping_mask` so wakeups can never be missed).
        let next_gen = self.generation.0.fetch_add(1, Ordering::SeqCst) + 1;

        // Only wake Condvar if an ACTIVE worker (tid < active) is actually asleep!
        // Idle unused workers (tid >= active) never trigger futex syscalls on the hot path.
        let active_mask = ((1u64 << active) - 1) & !1u64;
        if (self.sleeping_mask.0.load(Ordering::SeqCst) & active_mask) != 0 {
            let mut g = self.wake_mu.lock().unwrap();
            *g = next_gen;
            self.wake_cv.notify_all();
        }

        // Main thread immediately runs slice 0
        f(0, active);

        // Hybrid spin-then-yield barrier wait: ~40ns when all cores run, zero starvation if preempted!
        let expected = active - 1;
        let mut wait_spins = 0u32;
        while self.done_workers.0.load(Ordering::Acquire) < expected {
            if wait_spins < FAST_SPIN_ITERS {
                wait_spins += 1;
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

static GLOBAL_POOL: OnceLock<&'static SpinPool> = OnceLock::new();

fn pool() -> &'static SpinPool {
    *GLOBAL_POOL.get_or_init(|| {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        SpinPool::new(hw.clamp(1, 16))
    })
}

/// Configure active thread count for the persistent spin-wait inference pool.
pub fn configure(requested: usize) -> usize {
    pool().set_active_threads(requested.max(1))
}

/// Current active thread count.
#[inline]
pub fn num_threads() -> usize {
    pool().current_threads()
}

/// Report a completed inference step duration (in nanoseconds) to Android's ADPF
/// `APerformanceHintSession` so the PowerHAL sustains prime+big core clocks during
/// prefill and decode without thermal/scheduler downclocking. No-op on non-Android hosts.
#[inline]
pub fn notify_work_duration(actual_ns: i64) {
    #[cfg(target_os = "android")]
    {
        pool().report_work_duration(actual_ns);
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = actual_ns;
    }
}

/// Execute `f(tid, n_threads)` across `num_threads()` threads with ~40ns spin-barrier dispatch.
#[inline]
pub fn dispatch<F>(f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let p = pool();
    let n = p.current_threads();
    p.execute(n, &f);
}

/// Dynamically distribute `total` items across all active threads via a lock-free atomic cursor.
/// Automatically load-balances heterogeneous big.LITTLE Android phone cores AND avoids straggler
/// stalls when a core is preempted by OS/hypervisor work!
#[inline]
pub fn parallel_for_range<F>(total: usize, min_per_thread: usize, granularity: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let p = pool();
    let max_n = p.current_threads();
    let n = (total / min_per_thread.max(1)).clamp(1, max_n);
    if n <= 1 {
        f(0, total);
        return;
    }
    let gran = granularity.max(1);
    // ~4 dynamic chunks per thread: tiny atomic traffic (~24 fetch_adds total) while eliminating tail stalls!
    let lo = min_per_thread.max(8);
    let hi = lo.max(256);
    let raw_chunk = (total / (n * 4)).clamp(lo, hi);
    let chunk = ((raw_chunk + gran - 1) / gran) * gran;
    let cursor = AtomicUsize::new(0);

    p.execute(n, &|_tid, _active| loop {
        let start = cursor.fetch_add(chunk, Ordering::Relaxed);
        if start >= total {
            break;
        }
        let end = (start + chunk).min(total);
        f(start, end);
    });
}
