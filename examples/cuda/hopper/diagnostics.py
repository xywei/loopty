"""Hopper diagnostics for the BF16 example's generated instructions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from loopty.backends.cuda.build import Build

#: ptxas's words for a warpgroup MMA it could not keep asynchronous.
_SERIALIZED = re.compile(
    r"wgmma\.mma_async instructions are serialized|C75(04|09|10|14|20)")


@dataclass(frozen=True)
class Findings:
    """What ptxas and the SASS say about a build, as the tests read it."""

    serialized: tuple[str, ...]
    spills: tuple[str, ...]
    hgmma: int
    local_memory: int
    setmaxreg: int
    registers: tuple[str, ...]

    def failures(self, *, needs_setmaxreg: bool = False) -> list[str]:
        out = []
        if self.serialized:
            out.append("ptxas serialized the warpgroup MMA: " + self.serialized[0])
        if self.spills:
            out.append("spills or local memory: " + self.spills[0])
        if self.hgmma == 0:
            out.append("no HGMMA in the SASS")
        if self.local_memory:
            out.append(f"{self.local_memory} local-memory instructions in the SASS")
        if needs_setmaxreg and self.setmaxreg == 0:
            out.append("setmaxnreg asked for and no SETMAXREG in the SASS")
        return out


def ptxas_findings(build: Build) -> Findings:
    lines = build.ptxas_log.splitlines()
    serialized = tuple(line for line in lines if _SERIALIZED.search(line))
    spills = tuple(
        line for line in lines
        if re.search(r"\b[1-9]\d* bytes (spill (stores|loads)|stack frame)", line)
    )
    registers = tuple(line.strip() for line in lines
                      if "Used " in line and "registers" in line)
    sass = build.sass
    return Findings(
        serialized=serialized,
        spills=spills,
        hgmma=len(re.findall(r"\bHGMMA\b", sass)),
        local_memory=len(re.findall(r"\b(LDL|STL)\b", sass)),
        setmaxreg=len(re.findall(r"\bUSETMAXREG\b|\bSETMAXREG\b", sass)),
        registers=registers,
    )
