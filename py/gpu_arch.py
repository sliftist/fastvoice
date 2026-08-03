"""GPU architecture selection for the TensorRT pipeline.

A serialized TensorRT engine is tied to the architecture it was built on: an Ada
(sm_89) plan is rejected outright by a Blackwell (sm_120) runtime and vice versa,
so the two cards cannot share the files under results/. Everything that depends
on the card therefore hangs off one `--gpu` choice: which engine filenames are
read and written, and which compute capability the running device must report.

Engines are name-tagged rather than kept in per-arch directories so the untagged
files an older build produced still resolve for Ada without a migration step.
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GpuArch:
    name: str
    display: str
    engine_tag: str
    capability_major: int
    aliases: tuple[str, ...] = field(default_factory=tuple)
    # Untagged engines predate the multi-arch split and were all built on Ada.
    accepts_untagged_engines: bool = False

    def matches_capability(self, capability: tuple[int, int]) -> bool:
        return capability[0] == self.capability_major


ARCHS = (
    GpuArch(
        name='ada',
        display='RTX 40-series (Ada, sm_89)',
        engine_tag='sm89',
        capability_major=8,
        aliases=('4000', '40', '40-series', 'sm89', 'sm_89'),
        accepts_untagged_engines=True,
    ),
    GpuArch(
        name='blackwell',
        display='RTX 50-series (Blackwell, sm_120)',
        engine_tag='sm120',
        capability_major=12,
        aliases=('5000', '50', '50-series', 'sm120', 'sm_120'),
    ),
)

AUTO = 'auto'

# FP8 tensor cores start at Ada; anything older can't run the quantized encoder
# no matter which arch is selected.
MIN_FP8_CAPABILITY = (8, 9)


def gpu_choices() -> list[str]:
    choices = [AUTO]
    for arch in ARCHS:
        choices.append(arch.name)
        choices.extend(arch.aliases)
    return choices


def add_gpu_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        '--gpu', default=AUTO, choices=gpu_choices(), metavar='ARCH',
        help='GPU architecture the TRT engines are built for / loaded from: '
             + ', '.join(f'{a.name} ({a.aliases[0]}) = {a.display}' for a in ARCHS)
             + f'. Default {AUTO} = detect from the installed device.',
    )


def device_capability() -> tuple[int, int]:
    """Return (major, minor) for device 0 via cuda-python (no torch dep)."""
    from cuda.bindings import runtime as cudart
    err, major = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, 0)
    err, minor = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, 0)
    return (int(major), int(minor))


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
    supported = ', '.join(f'{a.name} ({a.display})' for a in ARCHS)
    raise RuntimeError(
        f'compute capability sm_{capability[0]}{capability[1]} is not one of the supported '
        f'architectures: {supported}')


def resolve_gpu_arch(value: str, *, verify_device: bool = True) -> GpuArch:
    """Turn a --gpu value into a GpuArch, checking it against the installed card.

    An explicit choice that disagrees with the device is fatal rather than a
    warning: the engines it selects would be rejected by the TRT runtime anyway,
    and the deserialize error names neither the expected nor the actual arch.
    """
    if value == AUTO:
        capability = device_capability()
        arch = arch_for_capability(capability)
        print(f'[gpu] detected sm_{capability[0]}{capability[1]} -> {arch.name} ({arch.display})')
        return arch

    arch = arch_by_name(value)
    if verify_device:
        capability = device_capability()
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
    print(f'[gpu] using {arch.name} ({arch.display})')
    return arch


def tagged_engine_name(name: str, arch: GpuArch) -> str:
    """'encoder_fp8.engine' -> 'encoder_fp8.sm120.engine' (non-engine names pass through)."""
    path = Path(name)
    if path.suffix != '.engine':
        return name
    return str(path.with_name(f'{path.stem}.{arch.engine_tag}{path.suffix}'))


def engine_candidates(name: str, arch: GpuArch) -> list[str]:
    """Filenames to try for `name`, most specific first."""
    tagged = tagged_engine_name(name, arch)
    if tagged == name:
        return [name]
    if arch.accepts_untagged_engines:
        return [tagged, name]
    return [tagged]
