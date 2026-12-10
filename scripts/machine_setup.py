"""
Machine-specific PyTensor setup, applied on import: compiler, macOS linker fix, core count.
"""
import multiprocessing
import platform
import subprocess

import pytensor

# -- PyTensor compiler --------------------------------------------------------
# Prof. Seifert needs the code line below to run PyMC on his machine
# Please just comment out instead of deleting it!
pytensor.config.cxx = "/usr/bin/clang++"


def _configure_macos_linker():
    """Remove PyTensor's unsupported -ld64 linker flag on macOS 27+."""
    if platform.system() != "Darwin" or int(platform.mac_ver()[0].split(".")[0]) < 27:
        return
    from pytensor.link.c.cmodule import GCC_compiler

    original_compile_args = GCC_compiler.compile_args

    def compile_args(march_flags=True):
        return [flag for flag in original_compile_args(march_flags) if flag != "-ld64"]

    GCC_compiler.compile_args = staticmethod(compile_args)


_configure_macos_linker()


def performance_core_count():
    """Number of performance cores (macOS sysctl), else all cores."""
    p = subprocess.run(
        ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
        capture_output=True,
        text=True,
    )
    return int(p.stdout) if p.returncode == 0 else multiprocessing.cpu_count()
