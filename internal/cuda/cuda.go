// Package cuda is a small binding to the CUDA Driver API and NVRTC.
//
// Both libraries are loaded with dlopen at run time instead of being linked, so:
//   - gpubench builds without the CUDA toolkit or headers (the few types it
//     needs are declared below), and
//   - the same binary runs everywhere; without a driver it reports that
//     cleanly, and `gpubench compile` still works if NVRTC is present.
//
// cgo can't call C function pointers directly, so each API function goes
// through a tiny C trampoline that casts the dlsym'd pointer and calls it.
// See docs/lessons/01-cgo-and-dlopen.md.
package cuda

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdlib.h>
#include <stddef.h>

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUevent;
typedef void* CUstream;
typedef unsigned long long CUdeviceptr;
typedef void* nvrtcProgram;

static void* lib_open(const char* name) { return dlopen(name, RTLD_NOW | RTLD_GLOBAL); }
static void* lib_sym(void* h, const char* name) { return dlsym(h, name); }
static const char* lib_err(void) { const char* e = dlerror(); return e ? e : "unknown dlopen error"; }

// ---- driver trampolines ----
static CUresult c_init(void* f, unsigned int fl) { return ((CUresult(*)(unsigned int))f)(fl); }
static CUresult c_int_out(void* f, int* v) { return ((CUresult(*)(int*))f)(v); }
static CUresult c_device_get(void* f, CUdevice* d, int o) { return ((CUresult(*)(CUdevice*, int))f)(d, o); }
static CUresult c_device_name(void* f, char* s, int n, CUdevice d) { return ((CUresult(*)(char*, int, CUdevice))f)(s, n, d); }
static CUresult c_device_attr(void* f, int* v, int a, CUdevice d) { return ((CUresult(*)(int*, int, CUdevice))f)(v, a, d); }
static CUresult c_device_mem(void* f, size_t* b, CUdevice d) { return ((CUresult(*)(size_t*, CUdevice))f)(b, d); }
static CUresult c_ctx_retain(void* f, CUcontext* c, CUdevice d) { return ((CUresult(*)(CUcontext*, CUdevice))f)(c, d); }
static CUresult c_ctx_set(void* f, CUcontext c) { return ((CUresult(*)(CUcontext))f)(c); }
static CUresult c_void(void* f) { return ((CUresult(*)(void))f)(); }
static CUresult c_module_load(void* f, CUmodule* m, const void* img) { return ((CUresult(*)(CUmodule*, const void*))f)(m, img); }
static CUresult c_module_unload(void* f, CUmodule m) { return ((CUresult(*)(CUmodule))f)(m); }
static CUresult c_module_fn(void* f, CUfunction* fn, CUmodule m, const char* n) { return ((CUresult(*)(CUfunction*, CUmodule, const char*))f)(fn, m, n); }
static CUresult c_mem_alloc(void* f, CUdeviceptr* p, size_t n) { return ((CUresult(*)(CUdeviceptr*, size_t))f)(p, n); }
static CUresult c_mem_free(void* f, CUdeviceptr p) { return ((CUresult(*)(CUdeviceptr))f)(p); }
static CUresult c_htod(void* f, CUdeviceptr d, const void* s, size_t n) { return ((CUresult(*)(CUdeviceptr, const void*, size_t))f)(d, s, n); }
static CUresult c_dtoh(void* f, void* d, CUdeviceptr s, size_t n) { return ((CUresult(*)(void*, CUdeviceptr, size_t))f)(d, s, n); }
static CUresult c_dtod(void* f, CUdeviceptr d, CUdeviceptr s, size_t n) { return ((CUresult(*)(CUdeviceptr, CUdeviceptr, size_t))f)(d, s, n); }
static CUresult c_memset8(void* f, CUdeviceptr p, unsigned char v, size_t n) { return ((CUresult(*)(CUdeviceptr, unsigned char, size_t))f)(p, v, n); }
static CUresult c_host_alloc(void* f, void** p, size_t n, unsigned int fl) { return ((CUresult(*)(void**, size_t, unsigned int))f)(p, n, fl); }
static CUresult c_host_free(void* f, void* p) { return ((CUresult(*)(void*))f)(p); }
static CUresult c_launch(void* f, CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                         unsigned bx, unsigned by, unsigned bz, unsigned smem, void** params) {
    return ((CUresult(*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                         unsigned, CUstream, void**, void**))f)(fn, gx, gy, gz, bx, by, bz, smem, 0, params, 0);
}
static CUresult c_event_create(void* f, CUevent* e) { return ((CUresult(*)(CUevent*, unsigned int))f)(e, 0); }
static CUresult c_event_record(void* f, CUevent e) { return ((CUresult(*)(CUevent, CUstream))f)(e, 0); }
static CUresult c_event_one(void* f, CUevent e) { return ((CUresult(*)(CUevent))f)(e); }
static CUresult c_event_elapsed(void* f, float* ms, CUevent a, CUevent b) { return ((CUresult(*)(float*, CUevent, CUevent))f)(ms, a, b); }
static CUresult c_error_string(void* f, CUresult r, const char** s) { return ((CUresult(*)(CUresult, const char**))f)(r, s); }

// ---- NVRTC trampolines ----
static int n_create(void* f, nvrtcProgram* p, const char* src, const char* name) {
    return ((int(*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*))f)(p, src, name, 0, 0, 0);
}
static int n_compile(void* f, nvrtcProgram p, int n, const char** opts) { return ((int(*)(nvrtcProgram, int, const char**))f)(p, n, opts); }
static int n_size(void* f, nvrtcProgram p, size_t* s) { return ((int(*)(nvrtcProgram, size_t*))f)(p, s); }
static int n_get(void* f, nvrtcProgram p, char* buf) { return ((int(*)(nvrtcProgram, char*))f)(p, buf); }
static int n_destroy(void* f, nvrtcProgram* p) { return ((int(*)(nvrtcProgram*))f)(p); }
static int n_version(void* f, int* a, int* b) { return ((int(*)(int*, int*))f)(a, b); }
static const char* n_errstr(void* f, int r) { return ((const char*(*)(int))f)(r); }
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"unsafe"
)

// ---------------------------------------------------------------------------
// library loading
// ---------------------------------------------------------------------------

type lib struct {
	h    unsafe.Pointer
	name string
	syms map[string]unsafe.Pointer
}

func openFirst(cands []string) (*lib, error) {
	var errs []string
	for _, c := range cands {
		cs := C.CString(c)
		h := C.lib_open(cs)
		C.free(unsafe.Pointer(cs))
		if h != nil {
			return &lib{h: h, name: c, syms: map[string]unsafe.Pointer{}}, nil
		}
		errs = append(errs, C.GoString(C.lib_err()))
	}
	return nil, fmt.Errorf("could not load any of %v: %v", cands, errs)
}

func (l *lib) sym(name string) (unsafe.Pointer, error) {
	if p, ok := l.syms[name]; ok {
		return p, nil
	}
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	p := C.lib_sym(l.h, cs)
	if p == nil {
		return nil, fmt.Errorf("%s: symbol %s not found", l.name, name)
	}
	l.syms[name] = p
	return p, nil
}

func (l *lib) must(name string) unsafe.Pointer {
	p, err := l.sym(name)
	if err != nil {
		panic(err) // only for symbols every supported driver exports
	}
	return p
}

// ---------------------------------------------------------------------------
// Driver API
// ---------------------------------------------------------------------------

// ErrNoDriver means libcuda could not be loaded (no NVIDIA driver on this machine).
var ErrNoDriver = errors.New("cuda: NVIDIA driver (libcuda.so.1) not found")

// Driver is a loaded libcuda.
type Driver struct {
	l *lib
}

// LoadDriver dlopens libcuda. Override the path with CREDITSCORE_LIBCUDA.
func LoadDriver() (*Driver, error) {
	cands := []string{"libcuda.so.1", "libcuda.so"}
	if p := os.Getenv("CREDITSCORE_LIBCUDA"); p != "" {
		cands = append([]string{p}, cands...)
	}
	l, err := openFirst(cands)
	if err != nil {
		return nil, fmt.Errorf("%w (%v)", ErrNoDriver, err)
	}
	d := &Driver{l: l}
	if err := d.check(C.c_init(l.must("cuInit"), 0)); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *Driver) check(r C.CUresult) error {
	if r == 0 {
		return nil
	}
	var s *C.char
	if f, err := d.l.sym("cuGetErrorString"); err == nil {
		C.c_error_string(f, r, &s)
	}
	if s != nil {
		return fmt.Errorf("cuda error %d: %s", int(r), C.GoString(s))
	}
	return fmt.Errorf("cuda error %d", int(r))
}

// Version returns the driver's CUDA version, e.g. 12040 for 12.4.
func (d *Driver) Version() int {
	var v C.int
	C.c_int_out(d.l.must("cuDriverGetVersion"), &v)
	return int(v)
}

// DeviceCount returns the number of CUDA devices.
func (d *Driver) DeviceCount() (int, error) {
	var n C.int
	err := d.check(C.c_int_out(d.l.must("cuDeviceGetCount"), &n))
	return int(n), err
}

// Props are the device properties gpubench uses.
type Props struct {
	Name           string `json:"name"`
	CCMajor        int    `json:"cc_major"`
	CCMinor        int    `json:"cc_minor"`
	SMs            int    `json:"sms"`
	ClockKHz       int    `json:"clock_khz"`
	MemClockKHz    int    `json:"mem_clock_khz"`
	BusWidthBits   int    `json:"bus_width_bits"`
	L2Bytes        int    `json:"l2_bytes"`
	MaxThreads     int    `json:"max_threads_per_block"`
	SharedPerBlock int    `json:"shared_per_block"`
	TotalMem       uint64 `json:"total_mem"`
	DriverVersion  int    `json:"driver_version"`
}

// fp32 cores per SM by compute capability, for the theoretical peak.
var coresPerSM = map[[2]int]int{
	{6, 0}: 64, {6, 1}: 128, {7, 0}: 64, {7, 5}: 64, {8, 0}: 64, {8, 6}: 128,
	{8, 7}: 128, {8, 9}: 128, {9, 0}: 128, {10, 0}: 128, {12, 0}: 128,
}

// PeakBandwidthGBs = 2 (double data rate) x memory clock x bus width.
func (p Props) PeakBandwidthGBs() float64 {
	return 2 * float64(p.MemClockKHz) * 1e3 * float64(p.BusWidthBits) / 8 / 1e9
}

// PeakFP32GFLOPS = SMs x cores/SM x 2 (FMA) x clock.
func (p Props) PeakFP32GFLOPS() float64 {
	c, ok := coresPerSM[[2]int{p.CCMajor, p.CCMinor}]
	if !ok {
		c = 64
	}
	return float64(p.SMs*c*2) * float64(p.ClockKHz) * 1e3 / 1e9
}

// Device is a CUDA device with its primary context.
type Device struct {
	d   *Driver
	dev C.CUdevice
	ctx C.CUcontext
	Props
}

// Open retains the primary context of device `ordinal` and makes it current.
//
// CUDA contexts are bound to OS threads, but goroutines move between threads.
// Callers must runtime.LockOSThread() on the goroutine that uses the device
// (gpubench's main does), and every call re-binds the context to be safe.
func (d *Driver) Open(ordinal int) (*Device, error) {
	dv := &Device{d: d}
	if err := d.check(C.c_device_get(d.l.must("cuDeviceGet"), &dv.dev, C.int(ordinal))); err != nil {
		return nil, err
	}
	if err := d.check(C.c_ctx_retain(d.l.must("cuDevicePrimaryCtxRetain"), &dv.ctx, dv.dev)); err != nil {
		return nil, err
	}
	if err := dv.bind(); err != nil {
		return nil, err
	}
	buf := make([]byte, 256)
	C.c_device_name(d.l.must("cuDeviceGetName"), (*C.char)(unsafe.Pointer(&buf[0])), 256, dv.dev)
	dv.Name = C.GoString((*C.char)(unsafe.Pointer(&buf[0])))
	attr := func(a int) int {
		var v C.int
		C.c_device_attr(d.l.must("cuDeviceGetAttribute"), &v, C.int(a), dv.dev)
		return int(v)
	}
	dv.CCMajor, dv.CCMinor = attr(75), attr(76)
	dv.SMs, dv.ClockKHz, dv.MemClockKHz = attr(16), attr(13), attr(36)
	dv.BusWidthBits, dv.L2Bytes = attr(37), attr(38)
	dv.MaxThreads, dv.SharedPerBlock = attr(1), attr(8)
	var mem C.size_t
	C.c_device_mem(d.l.must("cuDeviceTotalMem_v2"), &mem, dv.dev)
	dv.TotalMem = uint64(mem)
	dv.DriverVersion = d.Version()
	return dv, nil
}

func (dv *Device) bind() error {
	return dv.d.check(C.c_ctx_set(dv.d.l.must("cuCtxSetCurrent"), dv.ctx))
}

// Sync waits for all work on the device.
func (dv *Device) Sync() error {
	if err := dv.bind(); err != nil {
		return err
	}
	return dv.d.check(C.c_void(dv.d.l.must("cuCtxSynchronize")))
}

// Arch returns e.g. "compute_75" for NVRTC.
func (dv *Device) Arch() string { return fmt.Sprintf("compute_%d%d", dv.CCMajor, dv.CCMinor) }

// ---------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------

// Buffer is device memory. It is NOT managed by Go's garbage collector:
// call Free (gpubench uses defer).
type Buffer struct {
	dv    *Device
	Ptr   uint64
	Bytes int
}

// Alloc allocates device memory.
func (dv *Device) Alloc(n int) (*Buffer, error) {
	if n <= 0 {
		return nil, fmt.Errorf("cuda: invalid allocation size %d", n)
	}
	dv.bind()
	var p C.CUdeviceptr
	if err := dv.d.check(C.c_mem_alloc(dv.d.l.must("cuMemAlloc_v2"), &p, C.size_t(n))); err != nil {
		return nil, err
	}
	return &Buffer{dv: dv, Ptr: uint64(p), Bytes: n}, nil
}

// Free releases the buffer.
func (b *Buffer) Free() {
	if b == nil || b.Ptr == 0 {
		return
	}
	b.dv.bind()
	C.c_mem_free(b.dv.d.l.must("cuMemFree_v2"), C.CUdeviceptr(b.Ptr))
	b.Ptr = 0
}

// Upload copies host bytes to the device. Passing a pointer to a Go []byte for
// the duration of a C call is allowed by the cgo pointer rules: the slice holds
// no Go pointers and C doesn't keep it.
func (b *Buffer) Upload(src []byte) error {
	if len(src) > b.Bytes {
		return fmt.Errorf("cuda: upload of %d bytes into %d-byte buffer", len(src), b.Bytes)
	}
	if len(src) == 0 {
		return nil
	}
	b.dv.bind()
	return b.dv.d.check(C.c_htod(b.dv.d.l.must("cuMemcpyHtoD_v2"), C.CUdeviceptr(b.Ptr),
		unsafe.Pointer(&src[0]), C.size_t(len(src))))
}

// UploadPtr copies from raw host memory (e.g. a pinned HostBuffer).
func (b *Buffer) UploadPtr(src unsafe.Pointer, n int) error {
	b.dv.bind()
	return b.dv.d.check(C.c_htod(b.dv.d.l.must("cuMemcpyHtoD_v2"), C.CUdeviceptr(b.Ptr), src, C.size_t(n)))
}

// Download copies device bytes to the host.
func (b *Buffer) Download(dst []byte) error {
	if len(dst) > b.Bytes {
		return fmt.Errorf("cuda: download of %d bytes from %d-byte buffer", len(dst), b.Bytes)
	}
	if len(dst) == 0 {
		return nil
	}
	b.dv.bind()
	return b.dv.d.check(C.c_dtoh(b.dv.d.l.must("cuMemcpyDtoH_v2"), unsafe.Pointer(&dst[0]),
		C.CUdeviceptr(b.Ptr), C.size_t(len(dst))))
}

// DownloadPtr copies to raw host memory.
func (b *Buffer) DownloadPtr(dst unsafe.Pointer, n int) error {
	b.dv.bind()
	return b.dv.d.check(C.c_dtoh(b.dv.d.l.must("cuMemcpyDtoH_v2"), dst, C.CUdeviceptr(b.Ptr), C.size_t(n)))
}

// CopyFrom copies device to device.
func (b *Buffer) CopyFrom(src *Buffer, n int) error {
	b.dv.bind()
	return b.dv.d.check(C.c_dtod(b.dv.d.l.must("cuMemcpyDtoD_v2"), C.CUdeviceptr(b.Ptr), C.CUdeviceptr(src.Ptr), C.size_t(n)))
}

// Memset sets every byte.
func (b *Buffer) Memset(v byte) error {
	b.dv.bind()
	return b.dv.d.check(C.c_memset8(b.dv.d.l.must("cuMemsetD8_v2"), C.CUdeviceptr(b.Ptr), C.uchar(v), C.size_t(b.Bytes)))
}

// HostBuffer is page-locked (pinned) host memory, allocated by the driver.
type HostBuffer struct {
	dv    *Device
	Ptr   unsafe.Pointer
	Bytes int
}

// AllocHost allocates pinned host memory.
func (dv *Device) AllocHost(n int) (*HostBuffer, error) {
	dv.bind()
	var p unsafe.Pointer
	if err := dv.d.check(C.c_host_alloc(dv.d.l.must("cuMemHostAlloc"), &p, C.size_t(n), 0)); err != nil {
		return nil, err
	}
	return &HostBuffer{dv: dv, Ptr: p, Bytes: n}, nil
}

// Free releases pinned memory.
func (h *HostBuffer) Free() {
	if h == nil || h.Ptr == nil {
		return
	}
	h.dv.bind()
	C.c_host_free(h.dv.d.l.must("cuMemFreeHost"), h.Ptr)
	h.Ptr = nil
}

// ---------------------------------------------------------------------------
// modules, kernels, launches
// ---------------------------------------------------------------------------

// Module is a loaded PTX module.
type Module struct {
	dv *Device
	m  C.CUmodule
}

// Function is a kernel in a module.
type Function struct {
	dv   *Device
	f    C.CUfunction
	Name string
}

// LoadPTX loads PTX text (as produced by NVRTC.Compile).
func (dv *Device) LoadPTX(ptx string) (*Module, error) {
	dv.bind()
	cs := C.CString(ptx)
	defer C.free(unsafe.Pointer(cs))
	mod := &Module{dv: dv}
	if err := dv.d.check(C.c_module_load(dv.d.l.must("cuModuleLoadData"), &mod.m, unsafe.Pointer(cs))); err != nil {
		return nil, err
	}
	return mod, nil
}

// Function looks up an extern "C" kernel by name.
func (m *Module) Function(name string) (*Function, error) {
	m.dv.bind()
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	fn := &Function{dv: m.dv, Name: name}
	if err := m.dv.d.check(C.c_module_fn(m.dv.d.l.must("cuModuleGetFunction"), &fn.f, m.m, cs)); err != nil {
		return nil, fmt.Errorf("kernel %q: %w", name, err)
	}
	return fn, nil
}

// Unload frees the module.
func (m *Module) Unload() {
	m.dv.bind()
	C.c_module_unload(m.dv.d.l.must("cuModuleUnload"), m.m)
}

// Arg is one kernel argument: 4 or 8 raw bytes.
type Arg struct {
	bits uint64
	size int
}

// Ptr passes a device buffer.
func Ptr(b *Buffer) Arg { return Arg{bits: b.Ptr, size: 8} }

// I32 passes an int.
func I32(v int32) Arg { return Arg{bits: uint64(uint32(v)), size: 4} }

// I64 passes a long long.
func I64(v int64) Arg { return Arg{bits: uint64(v), size: 8} }

// F32 passes a float.
func F32(v float32) Arg { return Arg{bits: uint64(*(*uint32)(unsafe.Pointer(&v))), size: 4} }

// Dim3 is a grid or block shape.
type Dim3 [3]uint32

// Launch runs the kernel on the default stream (asynchronously).
//
// cuLaunchKernel wants void** pointing at each argument's value. Those must
// live in C memory: cgo forbids passing C a Go pointer to memory that itself
// contains Go pointers, and the args array would be exactly that.
func (fn *Function) Launch(grid, block Dim3, sharedMem uint32, args ...Arg) error {
	fn.dv.bind()
	n := len(args)
	var params *unsafe.Pointer
	if n > 0 {
		vals := C.malloc(C.size_t(8 * n))
		defer C.free(vals)
		ptrs := C.malloc(C.size_t(n) * C.size_t(unsafe.Sizeof(uintptr(0))))
		defer C.free(ptrs)
		pv := unsafe.Slice((*uint64)(vals), n)
		pp := unsafe.Slice((*unsafe.Pointer)(ptrs), n)
		for i, a := range args {
			pv[i] = a.bits // little-endian: a 4-byte arg reads its low half
			pp[i] = unsafe.Pointer(&pv[i])
		}
		params = (*unsafe.Pointer)(ptrs)
	}
	return fn.dv.d.check(C.c_launch(fn.dv.d.l.must("cuLaunchKernel"), fn.f,
		C.uint(grid[0]), C.uint(grid[1]), C.uint(grid[2]),
		C.uint(block[0]), C.uint(block[1]), C.uint(block[2]), C.uint(sharedMem), params))
}

// TimeMs records events around fn on the default stream and returns the GPU
// time in milliseconds. Events measure when the work ran on the device, not
// when the (asynchronous) launch call returned on the host.
func (dv *Device) TimeMs(fn func() error) (float64, error) {
	dv.bind()
	var a, b C.CUevent
	create := dv.d.l.must("cuEventCreate")
	if err := dv.d.check(C.c_event_create(create, &a)); err != nil {
		return 0, err
	}
	defer C.c_event_one(dv.d.l.must("cuEventDestroy_v2"), a)
	if err := dv.d.check(C.c_event_create(create, &b)); err != nil {
		return 0, err
	}
	defer C.c_event_one(dv.d.l.must("cuEventDestroy_v2"), b)
	C.c_event_record(dv.d.l.must("cuEventRecord"), a)
	if err := fn(); err != nil {
		return 0, err
	}
	C.c_event_record(dv.d.l.must("cuEventRecord"), b)
	if err := dv.d.check(C.c_event_one(dv.d.l.must("cuEventSynchronize"), b)); err != nil {
		return 0, err
	}
	var ms C.float
	if err := dv.d.check(C.c_event_elapsed(dv.d.l.must("cuEventElapsedTime"), &ms, a, b)); err != nil {
		return 0, err
	}
	return float64(ms), nil
}

// ---------------------------------------------------------------------------
// NVRTC
// ---------------------------------------------------------------------------

// NVRTC is a loaded runtime compiler. It needs no GPU.
type NVRTC struct {
	l *lib
}

// NVRTCCandidates lists where gpubench looks for libnvrtc: $CREDITSCORE_NVRTC,
// the CUDA toolkit, and pip's nvidia-cuda-nvrtc-cu12 wheel.
func NVRTCCandidates() []string {
	var c []string
	if p := os.Getenv("CREDITSCORE_NVRTC"); p != "" {
		c = append(c, p)
	}
	c = append(c, "libnvrtc.so.12", "libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so")
	for _, pat := range []string{
		"/usr/local/lib/python3*/*-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.*",
		"/usr/lib/python3*/*-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.*",
		os.Getenv("HOME") + "/.local/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.*",
	} {
		m, _ := filepath.Glob(pat)
		for _, p := range m {
			if filepath.Base(p) == "libnvrtc.so.12" {
				c = append(c, p)
			}
		}
	}
	return c
}

// LoadNVRTC dlopens libnvrtc.
func LoadNVRTC() (*NVRTC, error) {
	l, err := openFirst(NVRTCCandidates())
	if err != nil {
		return nil, fmt.Errorf("nvrtc not found (install the CUDA toolkit or `pip install nvidia-cuda-nvrtc-cu12`, or set CREDITSCORE_NVRTC): %v", err)
	}
	return &NVRTC{l: l}, nil
}

// Version returns NVRTC's (major, minor).
func (n *NVRTC) Version() (int, int) {
	var a, b C.int
	C.n_version(n.l.must("nvrtcVersion"), &a, &b)
	return int(a), int(b)
}

// Path is the library that was loaded.
func (n *NVRTC) Path() string { return n.l.name }

// CompileError carries NVRTC's log.
type CompileError struct{ Log string }

func (e *CompileError) Error() string { return "nvrtc compilation failed:\n" + e.Log }

// Compile turns CUDA C source into PTX. opts are NVRTC options such as
// "--gpu-architecture=compute_75". Returns (ptx, log).
func (n *NVRTC) Compile(src, name string, opts ...string) (string, string, error) {
	csrc, cname := C.CString(src), C.CString(name)
	defer C.free(unsafe.Pointer(csrc))
	defer C.free(unsafe.Pointer(cname))
	var prog C.nvrtcProgram
	if r := C.n_create(n.l.must("nvrtcCreateProgram"), &prog, csrc, cname); r != 0 {
		return "", "", fmt.Errorf("nvrtcCreateProgram: %s", C.GoString(C.n_errstr(n.l.must("nvrtcGetErrorString"), r)))
	}
	defer C.n_destroy(n.l.must("nvrtcDestroyProgram"), &prog)

	var copts **C.char
	if len(opts) > 0 {
		arr := C.malloc(C.size_t(len(opts)) * C.size_t(unsafe.Sizeof(uintptr(0))))
		defer C.free(arr)
		ps := unsafe.Slice((**C.char)(arr), len(opts))
		for i, o := range opts {
			ps[i] = C.CString(o)
			defer C.free(unsafe.Pointer(ps[i]))
		}
		copts = (**C.char)(arr)
	}
	rc := C.n_compile(n.l.must("nvrtcCompileProgram"), prog, C.int(len(opts)), copts)

	var logSize C.size_t
	C.n_size(n.l.must("nvrtcGetProgramLogSize"), prog, &logSize)
	logBuf := make([]byte, int(logSize)+1)
	C.n_get(n.l.must("nvrtcGetProgramLog"), prog, (*C.char)(unsafe.Pointer(&logBuf[0])))
	log := C.GoString((*C.char)(unsafe.Pointer(&logBuf[0])))
	if rc != 0 {
		return "", log, &CompileError{Log: log}
	}
	var ptxSize C.size_t
	C.n_size(n.l.must("nvrtcGetPTXSize"), prog, &ptxSize)
	ptx := make([]byte, int(ptxSize)+1)
	C.n_get(n.l.must("nvrtcGetPTX"), prog, (*C.char)(unsafe.Pointer(&ptx[0])))
	return C.GoString((*C.char)(unsafe.Pointer(&ptx[0]))), log, nil
}
