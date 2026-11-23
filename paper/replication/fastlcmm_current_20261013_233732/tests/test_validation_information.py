"""Validation must handle units without converting singularity to certainty."""
import importlib.util
from pathlib import Path
import pytest
import torch

path=Path(__file__).resolve().parents[1]/'validation/paper1/independent_information.py'
spec=importlib.util.spec_from_file_location('independent_information',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('units',[(1.,1.),(1e-8,1e8),(1e-4,1e4)])
def test_information_certificate_invariant_to_positive_units(units):
    matrix=torch.tensor([[2.,.4],[.4,3.]],dtype=torch.float64)
    units=torch.tensor(units,dtype=torch.float64)
    scaled=units[:,None]*matrix*units[None,:]
    certificate=module.information_certificate(scaled,normalize=True)
    assert certificate['positive']
    assert certificate['ridge']==certificate['damping']==0.
    assert certificate['min_eigenvalue']==pytest.approx(1.-.4/(6.**.5),abs=1e-14)


@pytest.mark.parametrize('matrix',[[[1.,1.],[1.,1.]],[[1.,2.],[2.,1.]],[[0.,0.],[0.,1.]]])
def test_information_certificate_rejects_singular_and_indefinite(matrix):
    information=torch.tensor(matrix,dtype=torch.float64)
    before=information.clone()
    assert not module.information_certificate(information,normalize=True)['positive']
    assert torch.equal(information,before)


def test_information_certificate_rejects_nonfinite():
    information=torch.tensor([[float('nan'),0.],[0.,1.]],dtype=torch.float64)
    assert not module.information_certificate(information,normalize=True)['positive']
