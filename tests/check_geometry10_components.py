"""Active Geometry10 SB3 component gate; historical checks remain in the base commit."""
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    raise SystemExit(pytest.main(['-q',str(ROOT/'SB3_workspace/tests/test_native_runtime.py')]))
