"""Keep every alias from the reference kernel and detect collector overflow."""
from pathlib import Path
here = Path(__file__).resolve().parent
source = (here/'../../ref/from2nextlongs.cu').read_text()
for old,new in [
    ('RESULTS_BUFFER_SIZE = 8;', 'RESULTS_BUFFER_SIZE = 65536;'),
    ('atomicInc(d_resIndex, RESULTS_BUFFER_SIZE - 1)', 'atomicAdd(d_resIndex, 1u)'),
    ('h_resCount = RESULTS_BUFFER_SIZE;', 'throw std::runtime_error("reference collector overflow");'),
]:
    assert source.count(old)==1
    source=source.replace(old,new)
(here/'collector.cu').write_text(source)
