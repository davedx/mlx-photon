"""Runtime hardware capability detection (Apple Silicon / Metal 4 NAX) and environment info."""

from functools import lru_cache
import platform
import warnings

import mlx.core as mx


@lru_cache(maxsize=1)
def _probe_metal4_nax_gpu() -> bool:
    """Compile and execute a 1-tile Metal 4 `mpp::tensor_ops::matmul2d` smoke probe on GPU."""
    try:
        k = mx.fast.metal_kernel(
            name="mfa_nax_hw_probe",
            input_names=["A", "B"],
            output_names=["C"],
            header=(
                "#include <metal_stdlib>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n"
                "using namespace mpp::tensor_ops;\n"
            ),
            source=(
                "auto Af = tensor<device bfloat, dextents<int, 2>, tensor_inline>("
                "const_cast<device bfloat*>(A), dextents<int, 2>(16, 16));\n"
                "auto Bf = tensor<device bfloat, dextents<int, 2>, tensor_inline>("
                "const_cast<device bfloat*>(B), dextents<int, 2>(16, 16));\n"
                "constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, true, false, "
                "matmul2d_descriptor::mode::multiply);\n"
                "matmul2d<desc, execution_simdgroup> mm;\n"
                "auto cT = mm.get_destination_cooperative_tensor<decltype(Af), decltype(Bf), float>();\n"
                "mm.run(Af, Bf, cT);\n"
                "if (thread_index_in_threadgroup == 0) C[0] = cT[0];\n"
            ),
            ensure_row_contiguous=True,
        )
        a = mx.zeros((16, 16), dtype=mx.bfloat16)
        b = mx.zeros((16, 16), dtype=mx.bfloat16)
        out = k(
            inputs=[a, b],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out)
        return True
    except Exception as exc:
        info = mx.device_info() if mx.metal.is_available() else {}
        arch = info.get("architecture", "unknown")
        warnings.warn(
            f"mlx-photon: Metal 4 NAX (mpp::tensor_ops::matmul2d) unavailable on '{arch}' "
            f"({type(exc).__name__}); falling back to MLX SDPA.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False


def has_metal4_nax() -> bool:
    """Return True if Metal 4 NAX is active and usable on the current default device.

    Never touches the GPU when the active default device is CPU (e.g. inside `with mx.stream(mx.cpu):`).
    """
    if mx.default_device().type != mx.DeviceType.gpu or not mx.metal.is_available():
        return False
    return _probe_metal4_nax_gpu()


def hardware_summary(probe_gpu: bool = True) -> dict:
    """Return hardware and software environment metadata for reproducible reports."""
    is_gpu = mx.default_device().type == mx.DeviceType.gpu
    info = mx.device_info() if (mx.metal.is_available() and (probe_gpu or is_gpu)) else {}
    return {
        "mlx_version": mx.__version__,
        "python_version": platform.python_version(),
        "macos_version": platform.mac_ver()[0],
        "active_device": str(mx.default_device()),
        "metal_available": mx.metal.is_available(),
        "device_name": info.get("device_name", "unknown"),
        "architecture": info.get("architecture", "unknown"),
        "memory_size_gb": round(info.get("memory_size", 0) / 1e9, 1) if info.get("memory_size") else None,
        "metal4_nax_supported": has_metal4_nax() if (probe_gpu and is_gpu) else False,
    }
