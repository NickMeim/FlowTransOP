"""Honor the package backend settings at the historical NumPy and tensor call sites."""
import os
import numpy as np
import torch

from utility import transact_align, transact_transform
from transact_utility_gpu import transact_align_gpu, transact_transform_gpu


def model_device():
    return torch.device(os.environ.get("FLOWTRANSOP_MODEL_DEVICE") or
                        ("cuda" if torch.cuda.is_available() else "cpu"))


def numpy_array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def align_numpy(xs, xt, *args, **kwargs):
    if os.environ.get("FLOWTRANSOP_TRANSACT_BACKEND") != "gpu":
        return transact_align(xs, xt, *args, **kwargs)
    a, b, tau, model = transact_align_gpu(xs, xt, *args, **kwargs,
                                          device=os.environ.get("FLOWTRANSOP_TRANSACT_DEVICE", "cuda"))
    return numpy_array(a), numpy_array(b), numpy_array(tau), model


def transform_numpy(x, model, space):
    if "device" in model:
        return numpy_array(transact_transform_gpu(x, model, space))
    return transact_transform(x, model, space)


def align_tensor(xs, xt, *args, **kwargs):
    backend = os.environ.get("FLOWTRANSOP_TRANSACT_BACKEND")
    if backend is None:
        return transact_align_gpu(xs, xt, *args, **kwargs)
    output_device = model_device()
    if backend == "cpu":
        kwargs.pop("device", None)
        if kwargs.get("grid", False) is None:
            kwargs.pop("grid")
        a, b, tau, model = transact_align(numpy_array(xs), numpy_array(xt), *args, **kwargs)
    else:
        kwargs["device"] = os.environ.get("FLOWTRANSOP_TRANSACT_DEVICE", "cuda")
        a, b, tau, model = transact_align_gpu(xs, xt, *args, **kwargs)
    dtype = xs.dtype if torch.is_tensor(xs) else torch.float32
    return tuple(torch.as_tensor(v, dtype=dtype, device=output_device) for v in (a, b, tau)) + (model,)


def transform_tensor(x, model, space):
    if "device" in model:
        value = transact_transform_gpu(x, model, space)
        return value.to(model_device()) if "FLOWTRANSOP_MODEL_DEVICE" in os.environ else value
    value = transact_transform(numpy_array(x), model, space)
    return torch.as_tensor(value, dtype=x.dtype if torch.is_tensor(x) else torch.float32, device=model_device())
