"""Run the requested Python function inside the GPU container."""

import importlib
import json
import os
from pathlib import Path
import runpy
import sys


def check_gpu(requested):
    if requested is None:
        return
    import torch

    actual = torch.cuda.get_device_name(0)
    model = actual.removeprefix("AMD Instinct ").removesuffix(" VF")
    if requested.casefold() not in (actual.casefold(), model.casefold()):
        raise ValueError(f"Requested GPU {requested!r}, worker has {actual!r}")


def load_function(entry, function_name, module_name):
    # A file can import other Python files from its own folder.
    sys.path.insert(0, str(entry.parent))
    if module_name == "__main__":
        names_in_file = runpy.run_path(str(entry))
        return names_in_file[function_name]

    # To import "maths.ops" from "src/maths/ops.py", Python needs "src" on its path.
    import_root = entry.parent
    if entry.name == "__init__.py":
        import_root = import_root.parent
    for _ in range(module_name.count(".")):
        import_root = import_root.parent
    sys.path.insert(0, str(import_root))
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def run_requested_function():
    entry = Path(sys.argv[1]).resolve()
    function_name = sys.argv[2]
    # Python already includes the runner's folder. Also allow imports from the project root.
    sys.path.insert(1, os.getcwd())

    # The SDK sends arguments in call.json. A CLI run calls the function with no arguments.
    call = {}
    call_file = Path(__file__).with_name("call.json")
    if call_file.is_file():
        call = json.loads(call_file.read_text())

    function = load_function(entry, function_name, call.get("module", "__main__"))
    requested_gpu = getattr(function, "_minimodal_gpu", call.get("gpu"))
    check_gpu(requested_gpu)
    args = call.get("args", [])
    kwargs = call.get("kwargs", {})
    return function(*args, **kwargs)


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as result_output:
        os.dup2(2, 1)
        result = run_requested_function()
        print(json.dumps(result, allow_nan=False), file=result_output)
