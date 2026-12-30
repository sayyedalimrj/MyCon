"""Linux x86_64 CPU setup and managed inference server. Run as a module."""

from pathlib import Path
import tempfile, sys, os, subprocess, hashlib, time, tarfile, urllib.request, platform, socket
from contextlib import contextmanager

PREFIX = "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/5037fcf163dd95d1e41d1974465f0898ed108ca2/"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/"
MODEL = "Qwen2.5-VL-3B-Instruct-Q4_K_M"
ASSETS = [
    (
        "https://github.com/ggml-org/llama.cpp/releases/download/b8500/llama-b8500-bin-ubuntu-x64.tar.gz",
        "f143ec751cc9cb5b2276305dd7264d02d95cb8f825e1b914a18d8cc08f1a0039",
    ),
    (
        PREFIX + MODEL + ".gguf",
        "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
    ),
    (
        PREFIX + "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904",
    ),
    (
        CLIP + "onnx/model_quantized.onnx",
        "0898a3facfdb27f0a041e57649b4989cfd094e4a0040d6ae75ed69917dfc7328",
    ),
    (
        CLIP + "tokenizer.json",
        "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    ),
]


def verified(p, sha):
    if not p.is_file():
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha


def prepare(d):
    d.mkdir(exist_ok=True, parents=True)
    files = []
    for url, sha in ASSETS:
        dest = d / url.rsplit("/", 1)[1]
        if not verified(dest, sha):
            tmp = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "--output", str(tmp), url], check=True
            )
            if not verified(tmp, sha):
                raise ValueError(f"Bad checksum {dest}")
            tmp.replace(dest)
        files.append(dest)
    return files


@contextmanager
def serve(d):
    if platform.system() != "Linux" or platform.machine() not in ("amd64", "x86_64"):
        raise RuntimeError("Use Linux x86_64 / WSL2 or an existing local server")
    archive, model, vision, *_ = prepare(d)
    with tempfile.TemporaryDirectory(dir=d) as td:
        with tarfile.open(archive) as tf:
            tf.extractall(td, filter="data")
        exe = next(Path(td).rglob("llama-server"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with (d / "server.log").open("w") as log:
            proc = subprocess.Popen(
                [
                    str(exe),
                    "-m",
                    str(model),
                    "--mmproj",
                    str(vision),
                    "-ngl",
                    "0",
                    "-np",
                    "2",
                    "-c",
                    "4096",
                    "-t",
                    "7",
                    "-tb",
                    "7",
                    "--no-warmup",
                    "--image-max-tokens",
                    "196",
                    "--cache-ram",
                    "0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--alias",
                    "vision",
                ],
                env=dict(os.environ, LD_LIBRARY_PATH=str(exe.parent)),
                stdout=log,
                stderr=log,
            )
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError("Server failed. See server.log")
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/health", timeout=2
                        ) as r:
                            if r.status == 200:
                                break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError("Server startup timeout")
                yield port
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    from .runner import main

    d = Path(
        os.environ.get("MYCON_WEIGHTS", Path.home() / ".cache/mycon-vision")
    ).resolve()
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    if "--help" in sys.argv:
        main()
    else:
        with serve(d) as port:
            sys.argv += [
                "--port",
                str(port),
                "--clip",
                str(d),
                "--model-id",
                MODEL + "-b8500",
            ]
            main()
