"""Linux guard for local inference. Block creating IPv4 or IPv6 sockets in this process and its children."""

import ctypes as c
import errno, socket, runpy, sys


class Filter(c.Structure):
    _fields_ = [
        ("arg", c.c_uint),
        ("op", c.c_int),
        ("x", c.c_uint64),
        ("y", c.c_uint64),
    ]


lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.restype = c.c_void_p
ctx = c.c_void_p(lib.seccomp_init(0x7FFF0000))
if not ctx.value:
    raise RuntimeError("filter allocation")
for name in [b"socket", b"socketpair"]:
    for net in [socket.AF_INET, socket.AF_INET6]:
        rule = Filter(0, 4, net, 0)
        if lib.seccomp_rule_add_array(
            ctx,
            0x50000 | errno.EPERM,
            lib.seccomp_syscall_resolve_name(name),
            1,
            c.byref(rule),
        ):
            raise RuntimeError("network filter")
if lib.seccomp_load(ctx):
    raise RuntimeError("offline mode unavailable")
lib.seccomp_release(ctx)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
