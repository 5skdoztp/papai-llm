"""Подавление известного шума компиляции torch.compile/Triton."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: F401  (инициализирует логгеры torch)

from moe_llm.trainer import quiet_compile_warnings


def main():
    log = logging.getLogger("torch._inductor.utils")
    quiet_compile_warnings()
    filters = [f for f in log.filters if getattr(f, "_drop_max_autotune", False)]
    assert len(filters) == 1
    f = filters[0]
    bad = logging.LogRecord(
        log.name, logging.WARNING, __file__, 0,
        "Not enough SMs to use max_autotune_gemm mode", (), None,
    )
    good = logging.LogRecord(
        log.name, logging.WARNING, __file__, 0, "другое предупреждение", (), None,
    )
    assert f.filter(bad) is False
    assert f.filter(good) is True

    import triton.runtime.build as tb

    orig = tb._build
    seen = []

    def fake(name, src, srcdir, library_dirs, include_dirs, libraries, ccflags):
        seen.append(list(ccflags or []))
        return "ok"

    tb._build = fake
    try:
        quiet_compile_warnings()
        wrapped = tb._build
        assert wrapped("n", "s", "d", [], [], [], ["-O3"]) == "ok"
        assert "-w" in seen[-1] and "-O3" in seen[-1]
        # повторный вызов не оборачивает функцию ещё раз
        quiet_compile_warnings()
        assert tb._build is wrapped
        assert wrapped("n", "s", "d", [], [], [], ["-w"]) == "ok"
        assert seen[-1].count("-w") == 1
    finally:
        tb._build = orig
    print("OK: шумные предупреждения компиляции подавляются")


if __name__ == "__main__":
    main()
