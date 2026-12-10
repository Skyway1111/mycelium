//! Thin RAII wrapper over a dlopen'ed OpenCL 1.2 ICD (zero crate dependencies).
//!
//! Every handle releases itself on drop. Host memory handed to the device is either copied
//! synchronously, `'static`, or a [`Pinned`] buffer that waits for its pending read before
//! exposing or freeing its memory. Kernels must not outlive the buffers bound to them; the
//! engines keep both in the same owning struct.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr;
use std::sync::OnceLock;

/// Shared OpenCL C prelude (constants, SplitMix64, Xoroshiro128++, noise helpers) prepended to every program.
pub const COMMON_CL: &str = include_str!("kernels/common.cl");

/// Device-side `ImprovedNoise` layout (256-byte permutation table + 4×`f32` offsets/pad = 272 B).
pub type NoisePod = [u8; 272];

pub type Result<T> = std::result::Result<T, String>;
type Raw = *mut c_void;

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;
const CL_PROFILING_COMMAND_START: u32 = 0x1282;
const CL_PROFILING_COMMAND_END: u32 = 0x1283;
const CL_MEM_READ_WRITE: u64 = 1 << 0;
const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_MEM_ALLOC_HOST_PTR: u64 = 1 << 4;
const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
const CL_MAP_READ: u64 = 1 << 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> Raw;
    fn dlsym(handle: Raw, symbol: *const c_char) -> Raw;
}

macro_rules! cl_api {
    ($($name:ident: fn($($arg:ty),*) -> $ret:ty;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        unsafe impl Send for Api {}
        unsafe impl Sync for Api {}
        impl Api {
            fn load() -> Result<Self> {
                // SAFETY: dlopen/dlsym on NUL-terminated names; symbols are transmuted to their
                // OpenCL 1.2 C signatures declared above.
                unsafe {
                    let handle = ["libOpenCL.so.1\0", "libOpenCL.so\0", "libnvidia-opencl.so.1\0"]
                        .iter()
                        .map(|n| dlopen(n.as_ptr() as *const c_char, 2))
                        .find(|h| !h.is_null())
                        .ok_or("Could not load libOpenCL.so.1")?;
                    Ok(Self { $($name: {
                        let p = dlsym(handle, concat!(stringify!($name), "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(format!("Missing OpenCL symbol {}", stringify!($name)));
                        }
                        std::mem::transmute::<Raw, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                    },)* })
                }
            }
        }
    };
}

cl_api! {
    clGetPlatformIDs: fn(u32, *mut Raw, *mut u32) -> i32;
    clGetDeviceIDs: fn(Raw, u64, u32, *mut Raw, *mut u32) -> i32;
    clGetDeviceInfo: fn(Raw, u32, usize, *mut c_void, *mut usize) -> i32;
    clCreateContext: fn(*const isize, u32, *const Raw, *const c_void, *mut c_void, *mut i32) -> Raw;
    clCreateCommandQueue: fn(Raw, Raw, u64, *mut i32) -> Raw;
    clCreateProgramWithSource: fn(Raw, u32, *const *const c_char, *const usize, *mut i32) -> Raw;
    clBuildProgram: fn(Raw, u32, *const Raw, *const c_char, *const c_void, *mut c_void) -> i32;
    clGetProgramBuildInfo: fn(Raw, Raw, u32, usize, *mut c_void, *mut usize) -> i32;
    clCreateKernel: fn(Raw, *const c_char, *mut i32) -> Raw;
    clCreateBuffer: fn(Raw, u64, usize, *mut c_void, *mut i32) -> Raw;
    clSetKernelArg: fn(Raw, u32, usize, *const c_void) -> i32;
    clEnqueueNDRangeKernel: fn(Raw, Raw, u32, *const usize, *const usize, *const usize, u32, *const Raw, *mut Raw) -> i32;
    clEnqueueReadBuffer: fn(Raw, Raw, u32, usize, usize, *mut c_void, u32, *const Raw, *mut Raw) -> i32;
    clEnqueueWriteBuffer: fn(Raw, Raw, u32, usize, usize, *const c_void, u32, *const Raw, *mut Raw) -> i32;
    clEnqueueMapBuffer: fn(Raw, Raw, u32, u64, usize, usize, u32, *const Raw, *mut Raw, *mut i32) -> *mut c_void;
    clEnqueueUnmapMemObject: fn(Raw, Raw, *mut c_void, u32, *const Raw, *mut Raw) -> i32;
    clGetEventProfilingInfo: fn(Raw, u32, usize, *mut c_void, *mut usize) -> i32;
    clWaitForEvents: fn(u32, *const Raw) -> i32;
    clFlush: fn(Raw) -> i32;
    clFinish: fn(Raw) -> i32;
    clRetainCommandQueue: fn(Raw) -> i32;
    clReleaseEvent: fn(Raw) -> i32;
    clReleaseMemObject: fn(Raw) -> i32;
    clReleaseKernel: fn(Raw) -> i32;
    clReleaseProgram: fn(Raw) -> i32;
    clReleaseCommandQueue: fn(Raw) -> i32;
    clReleaseContext: fn(Raw) -> i32;
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<Result<Api>> = OnceLock::new();
    API.get_or_init(Api::load).as_ref().map_err(Clone::clone)
}

fn check(err: i32, what: &str) -> Result<()> {
    if err == 0 { Ok(()) } else { Err(format!("OpenCL {} failed (code {})", what, err)) }
}

/// Calls an API entry point that reports errors through a trailing `*mut i32` out-param.
macro_rules! create {
    ($api:expr, $f:ident($($a:expr),*), $what:expr) => {{
        let mut err = 0i32;
        // SAFETY: arguments are live handles/pointers owned by the caller for the call's duration.
        let h = unsafe { ($api.$f)($($a,)* &mut err) };
        check(err, $what).map(|_| h)
    }};
}

/// An OpenCL GPU device (global index across all platforms).
#[derive(Clone)]
pub struct Device {
    raw: Raw,
    pub index: usize,
    pub name: String,
    pub cus: u32,
}
// SAFETY: device ids are immutable, thread-safe OpenCL handles.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({} SMs)", self.name, self.cus)
    }
}

/// All GPU devices on all platforms, in a stable global order.
pub fn gpus() -> Result<Vec<Device>> {
    let api = api()?;
    let mut n = 0u32;
    // SAFETY: standard two-call enumeration into correctly sized buffers.
    unsafe {
        check((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut n), "clGetPlatformIDs")?;
        let mut plats = vec![ptr::null_mut(); n as usize];
        check((api.clGetPlatformIDs)(n, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;
        let mut out = Vec::new();
        for plat in plats {
            let mut nd = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut nd) != 0 || nd == 0 {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); nd as usize];
            check((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, nd, devs.as_mut_ptr(), ptr::null_mut()), "clGetDeviceIDs")?;
            for raw in devs {
                let mut name = [0u8; 256];
                (api.clGetDeviceInfo)(raw, CL_DEVICE_NAME, name.len(), name.as_mut_ptr() as *mut c_void, ptr::null_mut());
                let mut cus = 0u32;
                (api.clGetDeviceInfo)(raw, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());
                let name = CStr::from_bytes_until_nul(&name).map_or_else(|_| "?".into(), |s| s.to_string_lossy().trim().to_string());
                out.push(Device { raw, index: out.len(), name, cus });
            }
        }
        Ok(out)
    }
}

/// GPU devices filtered by global index (`None` = all); errors if nothing matches.
pub fn select_gpus(filter: Option<&[usize]>) -> Result<Vec<Device>> {
    let devs: Vec<Device> = gpus()?.into_iter().filter(|d| filter.map_or(true, |f| f.contains(&d.index))).collect();
    if devs.is_empty() { Err("No matching OpenCL GPU devices found".into()) } else { Ok(devs) }
}

/// The first GPU device (the one single-GPU tools use).
pub fn first_gpu() -> Result<Device> {
    gpus()?.into_iter().next().ok_or_else(|| "No OpenCL GPU device found".into())
}

pub struct Context {
    api: &'static Api,
    raw: Raw,
    dev: Raw,
}
// SAFETY: OpenCL contexts are thread-safe.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: we own one reference to the context.
        unsafe { (self.api.clReleaseContext)(self.raw) };
    }
}

impl Context {
    pub fn new(dev: &Device) -> Result<Self> {
        let api = api()?;
        let raw = create!(api, clCreateContext(ptr::null(), 1, &dev.raw, ptr::null(), ptr::null_mut()), "clCreateContext")?;
        Ok(Self { api, raw, dev: dev.raw })
    }

    pub fn queue(&self) -> Result<Queue> {
        self.queue_with(false)
    }

    pub fn queue_with(&self, profiling: bool) -> Result<Queue> {
        let props = if profiling { CL_QUEUE_PROFILING_ENABLE } else { 0 };
        let raw = create!(self.api, clCreateCommandQueue(self.raw, self.dev, props), "clCreateCommandQueue")?;
        Ok(Queue { api: self.api, raw })
    }

    /// Builds `COMMON_CL` + `src` with `opts`. `MYCELIUM_NV_VERBOSE=1` prints the build log.
    pub fn program(&self, src: &str, opts: &str) -> Result<Program> {
        let srcs = [COMMON_CL, src];
        let ptrs = srcs.map(|s| s.as_ptr() as *const c_char);
        let lens = srcs.map(str::len);
        let raw = create!(self.api, clCreateProgramWithSource(self.raw, 2, ptrs.as_ptr(), lens.as_ptr()), "clCreateProgramWithSource")?;
        let prog = Program { api: self.api, raw };
        let verbose = std::env::var_os("MYCELIUM_NV_VERBOSE").is_some();
        let opts_c = CString::new(if verbose { format!("{opts} -cl-nv-verbose") } else { opts.to_string() })
            .map_err(|e| e.to_string())?;
        // SAFETY: program and device are live; options are NUL-terminated.
        let err = unsafe { (self.api.clBuildProgram)(raw, 1, &self.dev, opts_c.as_ptr(), ptr::null(), ptr::null_mut()) };
        if err != 0 || verbose {
            let log = prog.build_log(self.dev);
            if err != 0 {
                return Err(format!("OpenCL build failed ({}):\n{}", err, log));
            }
            eprintln!("=== OPENCL BUILD LOG ===\n{}", log);
        }
        Ok(prog)
    }

    /// Uninitialized device buffer of `len` elements (at least one).
    pub fn buffer<T: Copy>(&self, len: usize) -> Result<Buffer<T>> {
        let raw = create!(self.api, clCreateBuffer(self.raw, CL_MEM_READ_WRITE, len.max(1) * size_of::<T>(), ptr::null_mut()), "clCreateBuffer")?;
        Ok(Buffer { api: self.api, raw, len: len.max(1), _t: PhantomData })
    }

    /// Read-only device buffer initialized from `data` (copied synchronously).
    pub fn buffer_from<T: Copy>(&self, data: &[T]) -> Result<Buffer<T>> {
        let flags = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR;
        let raw = create!(self.api, clCreateBuffer(self.raw, flags, size_of_val(data).max(1), data.as_ptr() as *mut c_void), "clCreateBuffer(init)")?;
        Ok(Buffer { api: self.api, raw, len: data.len(), _t: PhantomData })
    }

    /// Page-locked host buffer mapped for reading, used as an async DMA destination.
    pub fn pinned<T: Copy>(&self, q: &Queue, len: usize) -> Result<Pinned<T>> {
        let bytes = len.max(1) * size_of::<T>();
        let raw = create!(self.api, clCreateBuffer(self.raw, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, ptr::null_mut()), "clCreateBuffer(pinned)")?;
        let buf = Buffer::<T> { api: self.api, raw, len: len.max(1), _t: PhantomData };
        let host = create!(self.api, clEnqueueMapBuffer(q.raw, raw, 1, CL_MAP_READ, 0, bytes, 0, ptr::null(), ptr::null_mut()), "clEnqueueMapBuffer")?;
        // SAFETY: keep the queue alive for the unmap in `Pinned::drop`.
        unsafe { (self.api.clRetainCommandQueue)(q.raw) };
        Ok(Pinned { buf, host: host as *mut T, queue: q.raw, pending: None })
    }
}

pub struct Program {
    api: &'static Api,
    raw: Raw,
}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: we own one reference to the program.
        unsafe { (self.api.clReleaseProgram)(self.raw) };
    }
}

impl Program {
    fn build_log(&self, dev: Raw) -> String {
        let mut sz = 0usize;
        // SAFETY: two-call query into a buffer of the reported size.
        unsafe {
            (self.api.clGetProgramBuildInfo)(self.raw, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut sz);
            let mut log = vec![0u8; sz.max(1)];
            (self.api.clGetProgramBuildInfo)(self.raw, dev, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, ptr::null_mut());
            String::from_utf8_lossy(&log).trim_end_matches('\0').to_string()
        }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let raw = create!(self.api, clCreateKernel(self.raw, c.as_ptr()), name)?;
        Ok(Kernel { api: self.api, raw })
    }
}

/// A kernel argument: a plain-old-data value or a device buffer.
pub trait KernelArg {
    fn size(&self) -> usize;
    fn as_ptr(&self) -> *const c_void;
}

macro_rules! pod_arg {
    ($($t:ty),*) => {$(
        impl KernelArg for $t {
            fn size(&self) -> usize { size_of::<$t>() }
            fn as_ptr(&self) -> *const c_void { self as *const $t as *const c_void }
        }
    )*};
}
pod_arg!(u32, i32, u64, f32, [f32; 2], [f32; 4]);

impl<T> KernelArg for Buffer<T> {
    fn size(&self) -> usize { size_of::<Raw>() }
    fn as_ptr(&self) -> *const c_void { &self.raw as *const Raw as *const c_void }
}

pub struct Kernel {
    api: &'static Api,
    raw: Raw,
}
// SAFETY: a kernel may move between threads; `!Sync` keeps `clSetKernelArg` single-threaded.
unsafe impl Send for Kernel {}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: we own one reference to the kernel.
        unsafe { (self.api.clReleaseKernel)(self.raw) };
    }
}

impl Kernel {
    pub fn arg(&self, i: u32, a: &dyn KernelArg) -> Result<()> {
        // SAFETY: `a` points to `a.size()` readable bytes; OpenCL copies them immediately.
        check(unsafe { (self.api.clSetKernelArg)(self.raw, i, a.size(), a.as_ptr()) }, "clSetKernelArg")
            .map_err(|e| format!("{e} (arg {i})"))
    }

    /// Sets consecutive arguments starting at index `first`.
    pub fn args(&self, first: u32, args: &[&dyn KernelArg]) -> Result<()> {
        args.iter().zip(first..).try_for_each(|(a, i)| self.arg(i, *a))
    }
}

pub struct Buffer<T> {
    api: &'static Api,
    raw: Raw,
    len: usize,
    _t: PhantomData<T>,
}
// SAFETY: memory objects are thread-safe OpenCL handles.
unsafe impl<T> Send for Buffer<T> {}
unsafe impl<T> Sync for Buffer<T> {}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: we own one reference; OpenCL defers the free until pending commands finish.
        unsafe { (self.api.clReleaseMemObject)(self.raw) };
    }
}

pub struct Event {
    api: &'static Api,
    raw: Raw,
}
unsafe impl Send for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: we own one reference to the event.
        unsafe { (self.api.clReleaseEvent)(self.raw) };
    }
}

impl Event {
    pub fn wait(&self) -> Result<()> {
        // SAFETY: waiting on one live event.
        check(unsafe { (self.api.clWaitForEvents)(1, &self.raw) }, "clWaitForEvents")
    }

    /// Device execution time (requires a profiling queue).
    pub fn duration_ns(&self) -> u64 {
        let (mut t0, mut t1) = (0u64, 0u64);
        // SAFETY: 8-byte queries into u64 locals.
        unsafe {
            (self.api.clGetEventProfilingInfo)(self.raw, CL_PROFILING_COMMAND_START, 8, &mut t0 as *mut u64 as *mut c_void, ptr::null_mut());
            (self.api.clGetEventProfilingInfo)(self.raw, CL_PROFILING_COMMAND_END, 8, &mut t1 as *mut u64 as *mut c_void, ptr::null_mut());
        }
        t1.saturating_sub(t0)
    }
}

/// Page-locked host memory that is the destination of at most one pending async read.
pub struct Pinned<T: Copy> {
    buf: Buffer<T>,
    host: *mut T,
    queue: Raw,
    pending: Option<Event>,
}
unsafe impl<T: Copy> Send for Pinned<T> {}

impl<T: Copy> Pinned<T> {
    /// Waits for the pending read (if any) and returns the host contents.
    pub fn wait(&mut self) -> Result<&[T]> {
        if let Some(ev) = self.pending.take() {
            ev.wait()?;
        }
        // SAFETY: the mapping holds `len` elements and no DMA into it is pending.
        Ok(unsafe { std::slice::from_raw_parts(self.host, self.buf.len) })
    }
}

impl<T: Copy> Drop for Pinned<T> {
    fn drop(&mut self) {
        if let Some(ev) = self.pending.take() {
            let _ = ev.wait();
        }
        // SAFETY: unmap the mapping created in `Context::pinned` on the retained queue.
        unsafe {
            (self.buf.api.clEnqueueUnmapMemObject)(self.queue, self.buf.raw, self.host as *mut c_void, 0, ptr::null(), ptr::null_mut());
            (self.buf.api.clFinish)(self.queue);
            (self.buf.api.clReleaseCommandQueue)(self.queue);
        }
    }
}

/// An in-order command queue. Dropping it waits for all enqueued work.
pub struct Queue {
    api: &'static Api,
    raw: Raw,
}
unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: drain pending commands, then release our reference.
        unsafe {
            (self.api.clFinish)(self.raw);
            (self.api.clReleaseCommandQueue)(self.raw);
        }
    }
}

static ZEROS: [u8; 4096] = [0; 4096];

impl Queue {
    fn launch(&self, k: &Kernel, gws: usize, lws: usize, ev: *mut Raw) -> Result<()> {
        // SAFETY: 1-D launch of a live kernel; work sizes are read during the call.
        check(unsafe { (self.api.clEnqueueNDRangeKernel)(self.raw, k.raw, 1, ptr::null(), &gws, &lws, 0, ptr::null(), ev) }, "clEnqueueNDRangeKernel")
    }

    pub fn run(&self, k: &Kernel, gws: usize, lws: usize) -> Result<()> {
        self.launch(k, gws, lws, ptr::null_mut())
    }

    /// Launch and return its event (for profiling queues).
    pub fn run_timed(&self, k: &Kernel, gws: usize, lws: usize) -> Result<Event> {
        let mut ev = ptr::null_mut();
        self.launch(k, gws, lws, &mut ev)?;
        Ok(Event { api: self.api, raw: ev })
    }

    /// Async zero-fill of the first `n` elements (`n * size_of::<T>() <= 4096`) from static memory.
    pub fn zero<T>(&self, b: &Buffer<T>) -> Result<()> {
        let bytes = (b.len * size_of::<T>()).min(ZEROS.len());
        // SAFETY: the source is `'static`, so a non-blocking write is sound.
        check(unsafe { (self.api.clEnqueueWriteBuffer)(self.raw, b.raw, 0, 0, bytes, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()) }, "zero buffer")
    }

    /// Blocking write of `data` to the start of `b`.
    pub fn write<T: Copy>(&self, b: &Buffer<T>, data: &[T]) -> Result<()> {
        assert!(data.len() <= b.len, "write past buffer end");
        // SAFETY: blocking write; `data` outlives the call.
        check(unsafe { (self.api.clEnqueueWriteBuffer)(self.raw, b.raw, 1, 0, size_of_val(data), data.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()) }, "clEnqueueWriteBuffer")
    }

    /// Blocking read of `out.len()` elements from the start of `b`.
    pub fn read<T: Copy>(&self, b: &Buffer<T>, out: &mut [T]) -> Result<()> {
        assert!(out.len() <= b.len, "read past buffer end");
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: blocking read into `out`, which outlives the call.
        check(unsafe { (self.api.clEnqueueReadBuffer)(self.raw, b.raw, 1, 0, size_of_val(out), out.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()) }, "clEnqueueReadBuffer")
    }

    /// Reads several small `u32` buffers with a single host sync (the last read blocks).
    pub fn read_all(&self, reads: &mut [(&Buffer<u32>, &mut [u32])]) -> Result<()> {
        let n = reads.len();
        for (i, (b, out)) in reads.iter_mut().enumerate() {
            assert!(out.len() <= b.len, "read past buffer end");
            let blocking = (i + 1 == n) as u32;
            // SAFETY: every destination is borrowed until this function returns, and the final
            // blocking read on this in-order queue completes after all earlier reads.
            check(unsafe { (self.api.clEnqueueReadBuffer)(self.raw, b.raw, blocking, 0, size_of_val(*out), out.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()) }, "clEnqueueReadBuffer")?;
        }
        Ok(())
    }

    /// Async read of the first `n` elements of `b` into `dst`; `dst.wait()` joins it.
    pub fn read_pinned<T: Copy>(&self, b: &Buffer<T>, dst: &mut Pinned<T>, n: usize) -> Result<()> {
        assert!(n <= b.len && n <= dst.buf.len, "read past buffer end");
        if let Some(ev) = dst.pending.take() {
            ev.wait()?;
        }
        let mut ev = ptr::null_mut();
        // SAFETY: `dst` keeps the mapping alive and refuses access until the event completes.
        check(unsafe { (self.api.clEnqueueReadBuffer)(self.raw, b.raw, 0, 0, n * size_of::<T>(), dst.host as *mut c_void, 0, ptr::null(), &mut ev) }, "clEnqueueReadBuffer(pinned)")?;
        dst.pending = Some(Event { api: self.api, raw: ev });
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        // SAFETY: live queue.
        check(unsafe { (self.api.clFlush)(self.raw) }, "clFlush")
    }
}
