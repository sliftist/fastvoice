"""GPU selection for the parakeet pipeline: which vendor backend runs the model, and which artefacts it loads.

Two backends exist. NVIDIA cards run pre-built TensorRT engines (FP8 or FP16 encoder per --precision, FP16 decoder/joiner) through the raw TRT runtime. AMD cards run the plain ONNX graphs through ONNX Runtime's DirectML EP — TensorRT, cupy and the FP8 quantized encoder are all CUDA-only, and DirectML is the only vendor-neutral GPU path that exists on Windows.

A serialized TensorRT engine is tied to the architecture it was built on: an Ada (sm_89) plan is rejected outright by a Blackwell (sm_120) runtime and vice versa, so the two cards cannot share the files under results/. Everything that depends on the card therefore hangs off one `--gpu` choice: which backend runs, which model/engine filenames are read and written, and which compute capability the running device must report.

Engines are name-tagged rather than kept in per-arch directories so the untagged files an older build produced still resolve for Ada without a migration step.
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_TENSORRT = 'tensorrt'
BACKEND_DIRECTML = 'directml'

DML_PROVIDER = 'DmlExecutionProvider'
# ORT device name for DirectML-resident OrtValues.
DML_DEVICE = 'dml'

# Encoder precision. Only the encoder has a choice: the decoder and joiner are FP16 on every backend. FP8 is
# the quantized encoder (PTQ'd by quantize_fp8.py, built strongly-typed so TRT honours the Q/DQ nodes); FP16 is
# the unquantized graph with TRT lowering it itself, which is the fallback when FP8's accuracy is in question.
PRECISION_FP8 = 'fp8'
PRECISION_FP16 = 'fp16'
PRECISION_AUTO = 'auto'


@dataclass(frozen=True)
class GpuArch:
    name: str
    display: str
    backend: str
    # Encoder artefact per precision; an arch simply doesn't list a precision it can't run.
    encoder_models: dict[str, str]
    default_precision: str
    decoder_model: str
    joiner_model: str
    engine_tag: str = ''
    # Only meaningful for the TensorRT backend; DirectML runs on any DX12 adapter regardless of what it reports.
    capability_major: int | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)
    # Untagged engines predate the multi-arch split and were all built on Ada.
    accepts_untagged_engines: bool = False

    def matches_capability(self, capability: tuple[int, int]) -> bool:
        return self.capability_major is not None and capability[0] == self.capability_major

    def encoder_model_for(self, precision: str) -> str:
        model = self.encoder_models.get(precision)
        if model is None:
            raise RuntimeError(
                f'--precision {precision} is not available on {self.name} ({self.display}); '
                f'it runs {", ".join(sorted(self.encoder_models))}.')
        return model

    def ort_providers(self) -> list[str]:
        if self.backend == BACKEND_DIRECTML:
            return [DML_PROVIDER, 'CPUExecutionProvider']
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']


ARCHS = (
    GpuArch(
        name='ada',
        display='NVIDIA RTX 40-series (Ada, sm_89)',
        backend=BACKEND_TENSORRT,
        encoder_models={
            PRECISION_FP8: 'encoder_fp8.engine',
            PRECISION_FP16: 'encoder_fp16.engine',
        },
        default_precision=PRECISION_FP8,
        decoder_model='decoder.engine',
        joiner_model='joiner.engine',
        engine_tag='sm89',
        capability_major=8,
        aliases=('4000', '40', '40-series', 'sm89', 'sm_89'),
        accepts_untagged_engines=True,
    ),
    GpuArch(
        name='blackwell',
        display='NVIDIA RTX 50-series (Blackwell, sm_120)',
        backend=BACKEND_TENSORRT,
        encoder_models={
            PRECISION_FP8: 'encoder_fp8.engine',
            PRECISION_FP16: 'encoder_fp16.engine',
        },
        default_precision=PRECISION_FP8,
        decoder_model='decoder.engine',
        joiner_model='joiner.engine',
        engine_tag='sm120',
        capability_major=12,
        aliases=('5000', '50', '50-series', 'sm120', 'sm_120'),
    ),
    GpuArch(
        name='amd',
        # DirectML is not actually AMD-specific — it drives any DX12 adapter, Intel Arc included — but AMD is the case that made us add it, and the vendor name is what someone reaches for.
        display='AMD / DirectX 12 GPU (ONNX Runtime DirectML)',
        backend=BACKEND_DIRECTML,
        # No FP8 on DirectML. The fp16 encoder graph keeps fp32 inputs/outputs and casts internally, so it takes the same feeds as the fp32 one.
        encoder_models={PRECISION_FP16: 'encoder_fp16.onnx'},
        default_precision=PRECISION_FP16,
        decoder_model='decoder.onnx',
        joiner_model='joiner.onnx',
        aliases=('radeon', 'directml', 'dml', 'rdna', '9000', '7000'),
    ),
)

AUTO = 'auto'

# FP8 tensor cores start at Ada; anything older can't run the quantized encoder no matter which arch is selected.
MIN_FP8_CAPABILITY = (8, 9)

EXTRA_CUDA = 'cuda'
EXTRA_DIRECTML = 'directml'

PCI_VENDOR_NVIDIA = 0x10DE

# TensorRT plans are tied to the OS as well as the architecture, and the checkout can be shared by a dual-boot
# machine, so Linux engines get their own names. Windows keeps the original ones.
PLATFORM_ENGINE_TAG = 'linux' if sys.platform.startswith('linux') else ''

# DXGI_ADAPTER_FLAG_SOFTWARE — the Basic Render Driver, present on every machine and never what we want.
_DXGI_ADAPTER_FLAG_SOFTWARE = 2
_DXGI_ERROR_NOT_FOUND = 0x887A0002 - (1 << 32)
_MAX_ADAPTERS = 16

# vtable slots, counting the inherited IUnknown/IDXGIObject methods.
_SLOT_RELEASE = 2
_SLOT_ENUM_ADAPTERS1 = 12
_SLOT_GET_DESC1 = 10

_IID_IDXGIFactory1 = (0x770aae78, 0xf26f, 0x4dba, (0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))


def gpu_choices() -> list[str]:
    choices = [AUTO]
    for arch in ARCHS:
        choices.append(arch.name)
        choices.extend(arch.aliases)
    return choices


def add_gpu_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        '--gpu', default=AUTO, choices=gpu_choices(), metavar='ARCH',
        help='GPU the model runs on: '
             + ', '.join(f'{a.name} ({a.aliases[0]}) = {a.display}' for a in ARCHS)
             + f'. Default {AUTO} = detect from the installed device.',
    )


def _linux_adapters() -> list[tuple[int, str]]:
    found = []
    for device in sorted(Path('/sys/bus/pci/devices').glob('*')):
        try:
            # PCI base class 0x03 = display controller.
            if int((device / 'class').read_text(), 16) >> 16 != 0x03:
                continue
            vendor = int((device / 'vendor').read_text(), 16)
            product = int((device / 'device').read_text(), 16)
        except (OSError, ValueError):
            continue
        found.append((vendor, f'PCI {device.name} {vendor:04x}:{product:04x}'))
    return found


def adapters() -> list[tuple[int, str]]:
    """(pci_vendor_id, description) for every physical GPU present, via DXGI (sysfs on Linux).

    DXGI rather than the display-adapter registry class: the registry keeps the driver entries of cards that
    have since been pulled out of the machine, so a box that used to have a GeForce still claims one.
    """
    if sys.platform.startswith('linux'):
        return _linux_adapters()

    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [('Data1', ctypes.c_uint32), ('Data2', ctypes.c_uint16),
                    ('Data3', ctypes.c_uint16), ('Data4', ctypes.c_ubyte * 8)]

    class LUID(ctypes.Structure):
        _fields_ = [('LowPart', ctypes.c_uint32), ('HighPart', ctypes.c_int32)]

    class AdapterDesc1(ctypes.Structure):
        _fields_ = [
            ('Description', ctypes.c_wchar * 128),
            ('VendorId', ctypes.c_uint32),
            ('DeviceId', ctypes.c_uint32),
            ('SubSysId', ctypes.c_uint32),
            ('Revision', ctypes.c_uint32),
            ('DedicatedVideoMemory', ctypes.c_size_t),
            ('DedicatedSystemMemory', ctypes.c_size_t),
            ('SharedSystemMemory', ctypes.c_size_t),
            ('AdapterLuid', LUID),
            ('Flags', ctypes.c_uint32),
        ]

    def vcall(this, slot, *argtypes_and_args):
        argtypes = argtypes_and_args[0]
        args = argtypes_and_args[1:]
        vtable = ctypes.cast(this, ctypes.POINTER(ctypes.c_void_p))[0]
        fn = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))[slot]
        proto = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, *argtypes)
        return proto(fn)(this, *args)

    try:
        dxgi = ctypes.WinDLL('dxgi')
    except (AttributeError, OSError):
        return []

    iid = GUID(_IID_IDXGIFactory1[0], _IID_IDXGIFactory1[1], _IID_IDXGIFactory1[2],
               (ctypes.c_ubyte * 8)(*_IID_IDXGIFactory1[3]))
    factory = ctypes.c_void_p()
    dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    dxgi.CreateDXGIFactory1.restype = ctypes.c_int32
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []

    found = []
    try:
        for i in range(_MAX_ADAPTERS):
            adapter = ctypes.c_void_p()
            hr = vcall(factory, _SLOT_ENUM_ADAPTERS1,
                       [wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)], i, ctypes.byref(adapter))
            if hr != 0:
                break
            try:
                desc = AdapterDesc1()
                if vcall(adapter, _SLOT_GET_DESC1,
                         [ctypes.POINTER(AdapterDesc1)], ctypes.byref(desc)) != 0:
                    continue
                if desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE:
                    continue
                found.append((int(desc.VendorId), desc.Description))
            finally:
                vcall(adapter, _SLOT_RELEASE, [])
    finally:
        vcall(factory, _SLOT_RELEASE, [])
    return found


def adapter_names() -> list[str]:
    """Names of the physical GPUs present, for logging."""
    try:
        return [name for _, name in adapters()]
    except Exception:
        return []


def precision_choices() -> list[str]:
    seen = [PRECISION_AUTO]
    for arch in ARCHS:
        for precision in arch.encoder_models:
            if precision not in seen:
                seen.append(precision)
    return seen


def add_precision_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        '--precision', default=PRECISION_AUTO, choices=precision_choices(),
        help='Encoder precision: '
             + ', '.join(f'{a.name} runs {"/".join(sorted(a.encoder_models))} '
                         f'(default {a.default_precision})' for a in ARCHS)
             + f'. Default {PRECISION_AUTO} = the selected GPU\'s default.',
    )


def resolve_precision(arch: GpuArch, value: str) -> str:
    """Turn a --precision value into one the arch actually has an encoder for."""
    precision = arch.default_precision if value == PRECISION_AUTO else value
    arch.encoder_model_for(precision)
    return precision


def device_capability() -> tuple[int, int]:
    """Return (major, minor) for CUDA device 0 via cuda-python (no torch dep)."""
    from cuda.bindings import runtime as cudart
    err, major = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, 0)
    err, minor = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, 0)
    return (int(major), int(minor))


def probe_cuda_capability() -> tuple[int, int] | None:
    """Compute capability of CUDA device 0, or None when there is no usable CUDA device.

    Every step here legitimately fails on an AMD box: the cuda-python wheel isn't installed at all (it lives in the `cuda` extra), and even where it is, cudaGetDeviceCount fails without an NVIDIA driver.
    """
    try:
        from cuda.bindings import runtime as cudart
    except Exception:
        return None
    try:
        err, count = cudart.cudaGetDeviceCount()
        if err != cudart.cudaError_t.cudaSuccess or count < 1:
            return None
        return device_capability()
    except Exception:
        return None


def probe_directml() -> bool:
    """Whether ONNX Runtime in this environment offers the DirectML EP."""
    try:
        import onnxruntime as ort
    except Exception:
        return False
    return DML_PROVIDER in ort.get_available_providers()


def arch_by_name(value: str) -> GpuArch:
    key = value.strip().lower()
    for arch in ARCHS:
        if key == arch.name or key in arch.aliases:
            return arch
    raise ValueError(f'unknown --gpu value {value!r}; expected one of {gpu_choices()}')


def arch_for_capability(capability: tuple[int, int]) -> GpuArch:
    for arch in ARCHS:
        if arch.matches_capability(capability):
            return arch
    supported = ', '.join(f'{a.name} ({a.display})' for a in ARCHS if a.backend == BACKEND_TENSORRT)
    raise RuntimeError(
        f'compute capability sm_{capability[0]}{capability[1]} is not one of the supported '
        f'NVIDIA architectures: {supported}')


def detect_arch() -> GpuArch:
    """Pick a backend from what is actually installed: CUDA device first, DirectML second."""
    adapters = ', '.join(adapter_names()) or 'unknown'
    capability = probe_cuda_capability()
    if capability is not None:
        arch = arch_for_capability(capability)
        print(f'[gpu] adapters=[{adapters}] cuda=sm_{capability[0]}{capability[1]} -> {arch.name} '
              f'({arch.display}, backend={arch.backend})')
        return arch
    if probe_directml():
        arch = arch_by_name('amd')
        print(f'[gpu] adapters=[{adapters}] cuda=absent directml=available -> {arch.name} '
              f'({arch.display}, backend={arch.backend})')
        return arch
    raise RuntimeError(
        f'no usable GPU backend: adapters=[{adapters}], no CUDA device reachable via cuda-python, and '
        f'onnxruntime does not offer {DML_PROVIDER}. Install the matching extra — '
        f'`yarn sync-cuda` for NVIDIA, `yarn sync-directml` for AMD.')


def detect_install_extra() -> str:
    """Which pyproject extra this machine needs, decided from adapter names alone.

    Install time is the one place the runtime probes are useless: neither cuda-python nor onnxruntime is
    installed yet, and the whole point of the call is to decide which of them to install.
    """
    present = adapters()
    listing = ', '.join(f'{name} (vendor 0x{vendor:04X})' for vendor, name in present) or 'unknown'
    for vendor, name in present:
        if vendor == PCI_VENDOR_NVIDIA:
            print(f'[gpu] adapters=[{listing}] matched {name!r} -> extra={EXTRA_CUDA}')
            return EXTRA_CUDA
    print(f'[gpu] adapters=[{listing}] no NVIDIA adapter -> extra={EXTRA_DIRECTML}')
    return EXTRA_DIRECTML


def resolve_gpu_arch(value: str, *, verify_device: bool = True) -> GpuArch:
    """Turn a --gpu value into a GpuArch, checking it against the installed card.

    An explicit choice that disagrees with the device is fatal rather than a warning: the engines it selects would be rejected by the TRT runtime anyway, and the deserialize error names neither the expected nor the actual arch.
    """
    if value == AUTO:
        return detect_arch()

    arch = arch_by_name(value)
    if verify_device and arch.backend == BACKEND_TENSORRT:
        capability = probe_cuda_capability()
        if capability is None:
            adapters = ', '.join(adapter_names()) or 'unknown'
            raise RuntimeError(
                f'--gpu {value} selects {arch.display}, which needs TensorRT, but no CUDA device is '
                f'reachable (adapters=[{adapters}]). Pass --gpu amd for the DirectML path.')
        if not arch.matches_capability(capability):
            actual = arch_for_capability(capability)
            raise RuntimeError(
                f'--gpu {value} selects {arch.display}, but device 0 reports '
                f'sm_{capability[0]}{capability[1]} ({actual.display}). '
                f'Pass --gpu {actual.aliases[0]} instead.')
        if capability < MIN_FP8_CAPABILITY:
            raise RuntimeError(
                f'Parakeet FP8 requires sm_{MIN_FP8_CAPABILITY[0]}{MIN_FP8_CAPABILITY[1]} '
                f'(Ada / RTX 40-series) or newer; device 0 is sm_{capability[0]}{capability[1]}.')
    if verify_device and arch.backend == BACKEND_DIRECTML and not probe_directml():
        raise RuntimeError(
            f'--gpu {value} selects {arch.display}, but onnxruntime here does not offer '
            f'{DML_PROVIDER}. Install it with `yarn sync-directml`.')
    print(f'[gpu] using {arch.name} ({arch.display}, backend={arch.backend})')
    return arch


def require_backend(arch: GpuArch, backend: str, what: str) -> None:
    if arch.backend != backend:
        raise RuntimeError(
            f'{what} requires the {backend} backend, but {arch.name} ({arch.display}) runs on '
            f'{arch.backend}.')


def tagged_engine_name(name: str, arch: GpuArch) -> str:
    """'encoder_fp8.engine' -> 'encoder_fp8.sm120.engine' (non-engine names and untagged backends pass through)."""
    path = Path(name)
    if path.suffix != '.engine' or not arch.engine_tag:
        return name
    tag = f'{arch.engine_tag}.{PLATFORM_ENGINE_TAG}' if PLATFORM_ENGINE_TAG else arch.engine_tag
    return str(path.with_name(f'{path.stem}.{tag}{path.suffix}'))


def engine_candidates(name: str, arch: GpuArch) -> list[str]:
    """Filenames to try for `name`, most specific first."""
    tagged = tagged_engine_name(name, arch)
    if tagged == name:
        return [name]
    if arch.accepts_untagged_engines and not PLATFORM_ENGINE_TAG:
        return [tagged, name]
    return [tagged]
