"""Package calls on the client and send them to the GPU worker over SSH."""

import inspect
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile


class RemoteError(RuntimeError):
    """A remote call failed."""


def function(*, gpu=None):
    """Give a top-level Python function a .remote() method."""
    if gpu is not None and not isinstance(gpu, str):
        raise TypeError("gpu must be a GPU model name")

    def decorate(fn):
        def remote(*args, **kwargs):
            return _call_remote(fn, args, kwargs)

        fn._minimodal_gpu = gpu
        fn.remote = remote
        return fn

    return decorate


def _call_remote(fn, args, kwargs):
    if fn.__qualname__ != fn.__name__ or not fn.__name__.isidentifier():
        raise ValueError("Define your remote function at the top level of a Python file")

    source = inspect.getsourcefile(fn)
    if not source or not Path(source).is_file():
        raise ValueError("Save your remote function in a Python file before calling it remotely")

    # When started with python -m, __spec__ gives us the importable module name.
    spec = sys.modules[fn.__module__].__spec__
    module = spec.name if spec else fn.__module__
    call = {"module": module, "args": args, "kwargs": kwargs}
    response = send_to_worker(source, fn.__name__, call=call)

    logs = response.stderr.decode(errors="replace")
    if response.returncode:
        raise RemoteError(logs.strip() or f"Remote command exited with code {response.returncode}")
    sys.stderr.write(logs)
    try:
        return json.loads(response.stdout)
    except (ValueError, UnicodeError) as error:
        raise RemoteError("Function exited without a valid JSON result") from error


def send_to_worker(entry, function_name, *, call=None, host=None, image=None, device=None):
    """Send the project and function name over SSH and wait for the worker to finish."""
    entry = Path(entry).resolve().relative_to(Path.cwd())
    image = image or setting("MINIMODAL_IMAGE")
    device = device or setting("MINIMODAL_DEVICE")
    if not image or image.startswith("-"):
        raise ValueError("Set MINIMODAL_IMAGE or pass --image")
    if not device:
        raise ValueError("Set MINIMODAL_DEVICE or pass --device")

    with project_bundle(entry, call) as bundle:
        # SDK calls read the JSON reply. CLI runs stream output to the terminal.
        return run_worker(
            host, "run", image, device, str(entry), function_name,
            stdin=bundle, capture_output=call is not None,
        )


def run_worker(host, *args, stdin=None, capture_output=False):
    """Run worker.sh on the VM over SSH."""
    host = host or setting("MINIMODAL_HOST")
    if not host:
        raise ValueError("Set MINIMODAL_HOST or pass --host")
    # Pass the contents of worker.sh to the remote shell.
    worker = Path(__file__).with_name("worker.sh").read_text()
    command = ["sh", "-c", worker, "worker.sh", *args]
    ssh = ["ssh", "-T"]
    if os.name == "posix":
        # Reuse an SSH connection for up to a minute between calls.
        ssh.extend([
            "-o", "ControlMaster=auto",
            "-o", "ControlPersist=60",
            "-o", "ControlPath=~/.ssh/minimodal-%C",
        ])
    ssh.extend(["--", host, shlex.join(command)])
    return subprocess.run(ssh, stdin=stdin, capture_output=capture_output)


@contextmanager
def project_bundle(entry, call=None):
    """Pack the current Git project, including local edits and new source files."""
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."]
    )
    # Git separates paths with a null byte so filenames can contain spaces or newlines.
    filenames = os.fsdecode(listing).split("\0")
    with tempfile.TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle, mode="w:gz", dereference=True) as archive:
            for name in filenames:
                path = Path(name)
                # Skip deleted files and paths that pass through a symlink.
                if not path.is_file() or path.resolve() != path.absolute():
                    continue
                if path.parts[0] == ".minimodal":
                    raise ValueError(".minimodal/ is reserved for the remote call")
                archive.add(path, recursive=False)
            if str(entry) not in archive.getnames():
                raise ValueError(f"{entry} is missing or excluded from the project")

            # Ship the runner and the SDK it makes available to the user's code.
            package = Path(__file__).parent
            archive.add(package / "invoke.py", arcname=".minimodal/invoke.py")
            for name in ("__init__.py", "client.py"):
                archive.add(package / name, arcname=f".minimodal/minimodal/{name}")
            if call is not None:
                data = json.dumps(call, allow_nan=False).encode()
                member = tarfile.TarInfo(".minimodal/call.json")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        bundle.seek(0)
        yield bundle


def setting(name, default=None):
    """Read a setting from the environment or a literal assignment in the project's .env."""
    if name in os.environ:
        return os.environ[name]
    config = Path(".env")
    if config.is_file():
        for line in config.read_text().splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip() == name:
                words = shlex.split(value, comments=True)
                return words[0] if words else default
    return default
