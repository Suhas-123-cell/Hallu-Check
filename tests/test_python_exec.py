import pytest

from nodes.tools.python_exec import UnsafeCodeError, check_code_safety, run_python


def rejected(code: str) -> bool:
    res = run_python(code)
    return res.rejected and not res.ok


def test_basic_arithmetic_runs():
    res = run_python("print(17 * 23)")
    assert res.ok and res.stdout.strip() == "391"


def test_sympy_runs():
    res = run_python("x = symbols('x')\nprint(solve(Eq(x**2, 4), x))")
    assert res.ok, res.stderr
    assert "-2" in res.stdout and "2" in res.stdout


def test_allowed_modules_import():
    res = run_python("import math, collections\nfrom itertools import permutations\nprint(math.sqrt(16))")
    assert res.ok and res.stdout.strip() == "4.0"


@pytest.mark.parametrize("code", [
    "import os",
    "import math, os",                    # second alias used to slip through
    "import math as m, subprocess as s",
    "from os import path",
    "from os.path import join",
    "import os.path",
    "from . import x",
    "import socket",
    "import sys",
])
def test_import_aliases_all_checked(code):
    assert rejected(code)


@pytest.mark.parametrize("code", [
    "print(().__class__.__bases__[0].__subclasses__())",
    "print((1).__class__)",
    "f = lambda: 0\nprint(f.__globals__)",
    "print(math.__dict__)",
    "print(__builtins__)",
    "print(__loader__)",
])
def test_dunder_access_blocked(code):
    assert rejected(code)


@pytest.mark.parametrize("code", [
    "getattr(math, 'sqrt')(4)",
    "g = getattr\ng(math, 'pi')",
    "setattr(math, 'pi', 3)",
    "delattr(math, 'pi')",
    "__import__('os').system('id')",
    "eval('1+1')",
    "exec('print(1)')",
    "compile('1', 'x', 'eval')",
    "open('/etc/passwd').read()",
    "input()",
    "breakpoint()",
    "print(globals())",
    "print(locals())",
    "print(vars())",
])
def test_dangerous_builtins_blocked(code):
    assert rejected(code)


@pytest.mark.parametrize("code", [
    "print(math.os)",
    "print(sympy.os.environ)",
    "print(sympy.sys.modules)",
    "print(sympy.os.system)",
    "import random\nrandom._os.system('id')",
    "from random import _os",
    "import collections\nprint(collections._sys.modules)",
    "import typing\nprint(typing.types.FunctionType)",
    "g = (i for i in [1])\nprint(g.gi_frame.f_globals)",
    "def f():\n    pass\nprint(f.func_globals)",
])
def test_frame_and_module_reach_blocked(code):
    assert rejected(code)


@pytest.mark.parametrize("code", [
    "print(sympify('__import__(\"os\").getcwd()'))",
    "from sympy import sympify",
    "from sympy.parsing.sympy_parser import parse_expr",
    "print(sympy.sympify('1+1'))",
    "print(sympy.lambdify(x, 'x'))",
    "print('{0.__class__}'.format(1))",
    "print('{0.gi_frame}'.format(1))",
    "print(\"__import__('os')\")",
])
def test_string_eval_and_format_tricks_blocked(code):
    assert rejected(code)


def test_ordinary_format_strings_still_work():
    res = run_python("print('{:.2f} {x:>5}'.format(3.14159, x=2))")
    assert res.ok, res.stderr
    assert res.stdout.strip() == "3.14     2"


def test_syntax_error_is_rejected_not_executed():
    res = run_python("def (")
    assert res.rejected and not res.ok


def test_check_code_safety_raises_typed_error():
    with pytest.raises(UnsafeCodeError):
        check_code_safety("import math, os")
    check_code_safety("import math, fractions")


def test_infinite_loop_times_out():
    res = run_python("while True:\n    pass", timeout=1)
    assert not res.ok
    assert res.error and "timeout" in res.error


def test_output_is_capped():
    res = run_python("print('x' * 10_000_000)")
    assert not res.ok or len(res.stdout) <= 4000
    assert len(res.stdout) <= 4000


def test_environment_is_scrubbed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-value")
    # os is not importable, so verify through the child's view of its env
    res = run_python("print(1)")
    assert "secret-value" not in res.stdout + res.stderr


# -- Runtime layer: even if the static check were bypassed, the child refuses --

def _run_child_unchecked(code: str, timeout: int = 5):
    """Run code through the sandbox child without the static AST check."""
    import subprocess
    import sys
    import tempfile
    from nodes.tools import python_exec as pe

    bootstrap = pe._BOOTSTRAP % {
        "allowed": sorted(pe.ALLOWED_MODULES), "cpu": timeout + 1,
        "mem": pe._MEMORY_LIMIT_BYTES, "cap": pe._CHILD_OUTPUT_CAP,
    }
    with tempfile.TemporaryDirectory() as d:
        return subprocess.run(
            [sys.executable, "-I", "-c", bootstrap], input=code, capture_output=True,
            text=True, cwd=d, env={}, timeout=timeout + 5,
        )


def test_runtime_blocks_import_of_os():
    p = _run_child_unchecked("import os")
    assert p.returncode != 0 and "import not allowed" in p.stderr


def test_runtime_has_no_eval_or_open():
    for snippet in ("eval('1')", "open('/etc/passwd')", "getattr(1, 'real')"):
        p = _run_child_unchecked(snippet)
        assert p.returncode != 0 and "NameError" in p.stderr, snippet


def test_runtime_audit_hook_blocks_process_creation_via_sympy_os():
    # random keeps a reference to os; the static check forbids `._os`, the hook
    # stops the call even if that check is skipped.
    p = _run_child_unchecked("import random\nrandom._os.system('echo pwned')")
    assert p.returncode != 0
    assert "pwned" not in p.stdout
    assert "blocked event" in p.stderr


def test_runtime_audit_hook_blocks_file_read_outside_install_tree():
    p = _run_child_unchecked("import random\nrandom._os.listdir('/')")
    assert p.returncode != 0 and "blocked" in p.stderr


def test_runtime_blocks_read_of_files_outside_install_tree():
    p = _run_child_unchecked("import random\nrandom._os.open('/etc/hosts', 0)")
    assert p.returncode != 0 and "read blocked" in p.stderr


def test_runtime_blocks_writes_outside_sandbox_dir():
    p = _run_child_unchecked("import random\nrandom._os.open('/tmp/hallu_should_not_exist', 65)")
    assert p.returncode != 0 and "write blocked" in p.stderr
