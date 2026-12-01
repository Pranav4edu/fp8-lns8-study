"""Run the new LNS8 tests and save immutable, host-labeled validation evidence."""
import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from lns8_core import LNS8


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True,help='New output directory; existing paths are rejected')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_lns8_core.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (args.out/'tests.txt').write_text(stream.getvalue())
    sources=list((ROOT/'src/lns8_core').glob('*.py'))+[ROOT/'tests/test_lns8_core.py',ROOT/'tests/lns8_reference.py',Path(__file__)]
    metadata={'created_utc':datetime.now(timezone.utc).isoformat(),
              'purpose':'operator validation; not an inference-accuracy or performance benchmark',
              'platform':platform.platform(),'machine':platform.machine(),'host':platform.node(),
              'python':sys.version,'numpy':importlib.metadata.version('numpy'),
              'command':sys.argv,'formats':[LNS8(f).metadata() for f in (4,8)],
              'reference':'independent Decimal, precision 80; direct real arithmetic and geometric-boundary search',
              'tests_run':result.testsRun,'success':result.wasSuccessful(),
              'exhaustive_comparisons_if_passed':{'formats':2,'operators':['multiply','add','subtract'],'ordered_pairs_per_operator_per_format':65536,'total':393216},
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (args.out/'validation.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(stream.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__': main()
