"""Check that each literal diagnostic key read by the runner has a producer."""
import re
from pathlib import Path


def test_no_orphan_info_reads():
    root = Path(__file__).resolve().parents[1]
    paths = [*(root / "src/gnss_fgo").rglob("*.py"), root / "examples/run_imu_gnss_tc.py"]
    source = "\n".join(path.read_text() for path in paths)
    writes = set(re.findall(r"""info\[['"](\w+)['"]\]\s*=""", source))
    reads = set(re.findall(r"""info(?:\.get\(|\[)['"](\w+)['"]""", source))
    assert not reads - writes, f"Missing diagnostic producers: {sorted(reads - writes)}"
