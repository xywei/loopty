import pytest
from benchmarks.panel_assembly import summary


def test_sass_summary_counts_sites_including_predicates():
    log = "Used 125 registers, 8 bytes spill stores, 4 bytes spill loads"
    result = summary(
        log,
        """
    /*00a0*/   @!P0 LDGSTS.E.BYPASS.128 [R2], [R3] ;
    /*00b0*/        LDGDEPBAR ;
    /*00c0*/        DEPBAR.LE SB0, 0x2 ;
    /*00d0*/        BAR.SYNC.DEFER_BLOCKING 0x0 ;
    /*00e0*/        DMMA.16x8x8 R32, R72, R96, R32 ;
    """,
    )
    assert result["instructions"] == 5
    assert set(result["opcodes"].values()) == {1}
    assert (result["registers"], result["spill_stores"], result["spill_loads"]) == (
        125,
        8,
        4,
    )
    with pytest.raises(ValueError, match="no instructions"):
        summary(log, "")
    with pytest.raises(ValueError, match="register"):
        summary("", "/*0100*/ RET ;")
