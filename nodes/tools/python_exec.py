"""Sandboxed execution of short Python snippets written by a small LLM.

Layers, outermost first:

1. Static AST check (`check_code_safety`): every alias of every import must be
   on an allowlist; dunder attributes, introspection builtins and a few
   attribute names that reach frames/globals are rejected.
2. Child process: `python -I`, empty environment, throw-away working
   directory, wall-clock timeout, process-group kill, rlimits (CPU, file size,
   open files, core, address space on Linux), capped stdout/stderr.
3. In the child, before the snippet runs: a restricted `__builtins__`
   (no eval/exec/compile/open/getattr/...) with an allowlisting `__import__`,
   and an audit hook that refuses process creation, sockets, ctypes,
   filesystem mutation, and reads outside the interpreter's own install tree.

This is defence in depth for model-written arithmetic, not a security
boundary against a determined attacker: run the service in a container
(see the Dockerfile) if untrusted users can reach it.
"""
from __future__ import annotations

import ast
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass

logger = logging.getLogger("hallu-check.python_exec")

ALLOWED_MODULES = frozenset({
    "math", "cmath", "fractions", "decimal", "statistics", "itertools",
    "functools", "collections", "heapq", "bisect", "operator", "random",
    "string", "re", "typing", "numbers", "copy", "datetime", "sympy",
})

# Names that must not appear anywhere (call, alias, argument default, ...).
BANNED_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "memoryview", "help", "exit", "quit", "__builtins__", "__loader__",
    # sympy entry points that eval() strings
    "sympify", "parse_expr", "parse_latex", "lambdify",
})

# Attributes that reach frames, globals or whole modules.
BANNED_ATTRS = frozenset({
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "tb_frame",
    "tb_next", "func_globals", "mro",
    "os", "sys", "subprocess", "builtins", "system", "popen", "modules",
    "_os", "_sys", "types", "warnings", "_warnings",
    "sympify", "parse_expr", "parse_latex", "lambdify",
})

_FORMAT_ATTR_RE = re.compile(r"\{\s*\w*\s*\.\s*[A-Za-z_]")

_DEFAULT_TIMEOUT = 5
_MAX_OUTPUT_CHARS = 4000
_MAX_CODE_CHARS = 20_000
_CHILD_OUTPUT_CAP = 200_000
_MEMORY_LIMIT_BYTES = 1 << 30

# Run in the child before the snippet. Keep imports cheap.
_PREAMBLE = (
    "import math, fractions, decimal, statistics, itertools, functools\n"
    "try:\n"
    "    import sympy\n"
    "    from sympy import symbols, solve, simplify, Rational, Eq\n"
    "except ImportError:\n"
    "    sympy = None\n"
)


class UnsafeCodeError(ValueError):
    """The snippet was refused by the static check; it was never executed."""


def _root(module: str) -> str:
    return module.split(".")[0]


def check_code_safety(code: str) -> None:
    """Raise UnsafeCodeError (or SyntaxError) if the snippet is not allowed."""
    if len(code) > _MAX_CODE_CHARS:
        raise UnsafeCodeError("code too long")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:  # every alias, not just the first
                if _root(alias.name) not in ALLOWED_MODULES:
                    raise UnsafeCodeError(f"Unsafe import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise UnsafeCodeError("Relative imports are not allowed")
            if _root(node.module or "") not in ALLOWED_MODULES:
                raise UnsafeCodeError(f"Unsafe import: {node.module}")
            for alias in node.names:
                if alias.name in BANNED_NAMES or alias.name in BANNED_ATTRS:
                    raise UnsafeCodeError(f"Unsafe import name: {alias.name}")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                raise UnsafeCodeError(f"Unsafe name: {node.id}")
            if node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
                raise UnsafeCodeError(f"Unsafe name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise UnsafeCodeError(f"Dunder attribute access: {node.attr}")
            if node.attr in BANNED_ATTRS or node.attr in BANNED_NAMES:
                raise UnsafeCodeError(f"Unsafe attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "__" in node.value:
                raise UnsafeCodeError("String contains '__'")
            if _FORMAT_ATTR_RE.search(node.value):
                raise UnsafeCodeError("Attribute access inside a format string")


# Child-side bootstrap. Reads the snippet from stdin, applies limits, installs
# the audit hook and restricted builtins, then runs the snippet.
_BOOTSTRAP = r'''
import builtins, os, sys

_ALLOWED = frozenset(%(allowed)r)
_CPU = %(cpu)d
_MEM = %(mem)d
_CAP = %(cap)d
_PREAMBLE = %(preamble)r

try:
    import resource
    for _n, _v in (("RLIMIT_CPU", _CPU), ("RLIMIT_FSIZE", 1 << 20),
                   ("RLIMIT_NOFILE", 64), ("RLIMIT_CORE", 0)):
        try:
            resource.setrlimit(getattr(resource, _n), (_v, _v))
        except (ValueError, OSError):
            pass
    if sys.platform.startswith("linux"):
        try:
            resource.setrlimit(resource.RLIMIT_AS, (_MEM, _MEM))
        except (ValueError, OSError):
            pass
except ImportError:
    pass

code = sys.stdin.read()

_real = os.path.realpath
_roots = tuple(sorted({_real(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path) if p}))
_tmp = _real(os.getcwd())
_W = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _under(p, bases):
    return any(p == b or p.startswith(b + os.sep) for b in bases)


_DENY_PREFIX = ("subprocess.", "socket.", "ctypes.", "shutil.", "pty.", "webbrowser.")
_DENY = frozenset({
    "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
    "os.forkpty", "os.kill", "os.killpg", "os.remove", "os.rename",
    "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.symlink", "os.link",
    "os.truncate", "os.chdir", "os.chroot", "os.putenv", "os.unsetenv",
    "os.startfile", "os.setuid", "os.setgid",
})


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        if isinstance(path, int):
            return
        p = _real(os.fsdecode(path))
        writing = bool(mode and any(c in str(mode) for c in "wax+")) or \
            (isinstance(flags, int) and bool(flags & _W))
        if writing:
            if not _under(p, (_tmp,)):
                raise PermissionError("write blocked: " + p)
        elif not _under(p, _roots + (_tmp,)):
            raise PermissionError("read blocked: " + p)
    elif event in ("os.listdir", "os.scandir"):
        path = args[0]
        if path is not None and not isinstance(path, int):
            if not _under(_real(os.fsdecode(path)), _roots + (_tmp,)):
                raise PermissionError("listdir blocked")
    elif event in _DENY or event.startswith(_DENY_PREFIX):
        raise PermissionError("blocked event: " + event)


class _Capped:
    def __init__(self, stream):
        self._s = stream
        self._n = 0

    def write(self, text):
        self._n += len(text)
        if self._n > _CAP:
            self._s.flush()
            os._exit(3)
        return self._s.write(text)

    def flush(self):
        self._s.flush()

    def __getattr__(self, name):
        return getattr(self._s, name)


sys.stdout = _Capped(sys.stdout)
sys.stderr = _Capped(sys.stderr)

_real_import = builtins.__import__


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in _ALLOWED:
        raise ImportError("import not allowed: " + name)
    return _real_import(name, globals, locals, fromlist, level)


_DROP = ("eval", "exec", "compile", "open", "input", "breakpoint", "getattr",
         "setattr", "delattr", "globals", "locals", "vars", "memoryview",
         "help", "exit", "quit", "copyright", "credits", "license")
_safe = {k: v for k, v in vars(builtins).items() if k not in _DROP}
_safe["__import__"] = _safe_import

# Import the preamble modules with real builtins BEFORE the audit hook is
# installed: sympy pulls in ctypes (gmpy probe), which the hook forbids.
_pre = {}
exec(_PREAMBLE, _pre)
_env = {k: v for k, v in _pre.items() if not k.startswith("__")}
_env.update({"__builtins__": _safe, "__name__": "__main__"})
_compiled = compile(code, "<snippet>", "exec")
sys.addaudithook(_hook)
exec(_compiled, _env)
'''


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str
    error: str | None  # populated on timeout / launch failure / rejection
    rejected: bool = False  # True when the static check refused to run it

    def render(self) -> str:
        if self.error:
            return f"[python error: {self.error}]"
        if self.ok:
            out = self.stdout.strip()
            return f"[python result]\n{out}" if out else "[python result: (no stdout)]"
        return f"[python error]\n{self.stderr.strip()[:500]}"


def bootstrap_source(timeout: int) -> str:
    return _BOOTSTRAP % {
        "allowed": sorted(ALLOWED_MODULES),
        "cpu": int(timeout) + 1,
        "mem": _MEMORY_LIMIT_BYTES,
        "cap": _CHILD_OUTPUT_CAP,
        "preamble": _PREAMBLE,
    }


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()


def run_python(code: str, timeout: int = _DEFAULT_TIMEOUT) -> ExecResult:
    if not code or not code.strip():
        return ExecResult(ok=False, stdout="", stderr="", error="empty code")

    try:
        check_code_safety(code)
    except (ValueError, SyntaxError) as e:
        return ExecResult(ok=False, stdout="", stderr="", error=str(e), rejected=True)

    bootstrap = bootstrap_source(timeout)

    try:
        with tempfile.TemporaryDirectory(prefix="hallu_pyexec_") as tmpdir:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", bootstrap],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=tmpdir,
                env={"PYTHONIOENCODING": "utf-8"},
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(code, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                proc.communicate()
                logger.warning("python_exec | snippet timed out after %ds", timeout)
                return ExecResult(ok=False, stdout="", stderr="", error=f"timeout after {timeout}s")
            finally:
                if proc.poll() is None:
                    _kill_group(proc)
    except Exception as e:
        logger.warning("python_exec | launch failed: %s", e)
        return ExecResult(ok=False, stdout="", stderr="", error=str(e))

    stdout = (stdout or "")[:_MAX_OUTPUT_CHARS]
    stderr = (stderr or "")[:_MAX_OUTPUT_CHARS]
    ok = proc.returncode == 0

    if not ok:
        logger.info("python_exec | non-zero exit (%d). stderr: %s", proc.returncode, stderr[:200])

    return ExecResult(ok=ok, stdout=stdout, stderr=stderr, error=None)
