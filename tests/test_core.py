import numpy as np
import pytest
from digital_twin.signals import generate_windows,extract_features
from digital_twin.health import FixedHMM,AdaptiveHMM,HSMM
from digital_twin.twin import SensorStream
from digital_twin.optimization import MaintenanceOptimizer

def test_windows():
    assert len(list(generate_windows(np.arange(4096))))==3
    assert list(SensorStream([1,2,3]))==[1,2,3]

def test_features():
    f=extract_features(np.sin(np.arange(4096)*.1)); assert f.shape==(3,11); assert np.isfinite(f.to_numpy()).all()

@pytest.mark.parametrize('kind',[FixedHMM,AdaptiveHMM,HSMM])
def test_health(kind):
    a=np.full((3,3),.1); np.fill_diagonal(a,.8); args=(a,np.array([-1,0,1]),np.ones(3),np.ones(3)/3); m=kind(*args,**({'durations':np.ones((3,10))/10} if kind is HSMM else {}))
    for x in [-1,0,1]: m.update(x)
    assert np.isclose(m.belief.sum(),1); assert np.allclose(m.forecast().sum(1),1)

def test_maintenance():
    model=MaintenanceOptimizer([0,0,1]); outcomes=model.outcomes([[0,0,0],[1,0,0]]); assert outcomes[1,3]<outcomes[0,3]
