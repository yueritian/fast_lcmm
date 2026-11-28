"""Release provenance accepts metadata changes without hiding numerical changes."""
from pathlib import Path
import hashlib
import importlib.util
import json
import pytest

SPEC=importlib.util.spec_from_file_location('release_checks',Path(__file__).parents[1]/'replication/release_source.py')
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def release(tmp_path):
    (tmp_path/'replication').mkdir()
    source=tmp_path/'src/fast_lcmm';source.mkdir(parents=True)
    original=b'__version__ = "1.1.1.dev1"\r\n'
    (source/'__init__.py').write_bytes(original.replace(b'1.1.1.dev1',b'1.2.0'))
    (source/'_fit.py').write_bytes(b'def fit(): return 1\n')
    (source/'inference_mult.py').write_bytes(b'def infer(): return 2\n')
    (tmp_path/'pyproject.toml').write_text('[project]\nversion="1.2.0"\n',encoding='utf-8')
    baseline={'engine_sha256':{'src/fast_lcmm/__init__.py':digest(original),
                              'src/fast_lcmm/_fit.py':digest((source/'_fit.py').read_bytes())}}
    (tmp_path/'replication/CURRENT_RELEASE_SOURCE.json').write_text(json.dumps(baseline),encoding='utf-8')
    manifest={'version':'1.2.0','engine_sha256':{},'source_sha256':{},
              'version_metadata_compatibility':{'path':'src/fast_lcmm/__init__.py',
               'reference_version':'1.1.1.dev1','reference_sha256':digest(original)}}
    def refresh():
        manifest['source_sha256']={p.relative_to(tmp_path).as_posix():digest(p.read_bytes()) for p in source.glob('*.py')}
        manifest['engine_sha256']=dict(manifest['source_sha256'])
        (tmp_path/'replication/RELEASE_SOURCE.json').write_text(json.dumps(manifest),encoding='utf-8')
    refresh()
    return tmp_path,baseline['engine_sha256'],manifest,refresh


def test_release_source_and_current_fit_manifest_match(release):
    root,_,manifest,_=release
    assert MODULE.verify_source(root)['version']=='1.2.0'
    result=MODULE.verify_fitting_reference(manifest['engine_sha256'],root)
    assert result['metadata_only_differences']==[]


def test_only_the_declared_version_assignment_can_differ(release):
    root,baseline,_,_=release
    result=MODULE.verify_fitting_reference(baseline,root)
    assert result['metadata_only_differences']==['src/fast_lcmm/__init__.py']
    assert result['numerical_fitting_sources_match']


def test_modified_numerical_source_is_not_a_metadata_change(release):
    root,baseline,_,refresh=release
    (root/'src/fast_lcmm/_fit.py').write_text('def fit(): return 999\n',encoding='utf-8')
    refresh()  # a different current release still cannot reuse incompatible fits
    with pytest.raises(ValueError,match='Saved fitting source differs'):
        MODULE.verify_fitting_reference(baseline,root)


def test_extra_init_code_is_not_a_version_only_change(release):
    root,baseline,_,refresh=release
    path=root/'src/fast_lcmm/__init__.py';path.write_bytes(path.read_bytes()+b'OTHER = 1\n')
    refresh()
    with pytest.raises(ValueError,match='not limited to version metadata'):
        MODULE.verify_fitting_reference(baseline,root)


def test_a_saved_manifest_cannot_omit_fitting_modules(release):
    root,baseline,_,_=release
    baseline.pop('src/fast_lcmm/_fit.py')
    with pytest.raises(ValueError,match='file set differs'):
        MODULE.verify_fitting_reference(baseline,root)


def test_duplicate_module_basenames_are_rejected(release):
    root,baseline,_,_=release
    baseline['other/_fit.py']=baseline['src/fast_lcmm/_fit.py']
    with pytest.raises(ValueError,match='Ambiguous'):
        MODULE.verify_fitting_reference(baseline,root)


def test_unlisted_python_source_is_rejected(release):
    root,_,_,_=release
    (root/'src/fast_lcmm/unlisted.py').write_text('x=1\n',encoding='utf-8')
    with pytest.raises(ValueError,match='file set differs'):
        MODULE.verify_source(root)


def test_source_changes_require_an_updated_manifest(release):
    root,_,_,_=release
    (root/'src/fast_lcmm/inference_mult.py').write_text('x=1\n',encoding='utf-8')
    with pytest.raises(ValueError,match='checksum differs'):
        MODULE.verify_source(root)


def test_package_version_must_match_manifest(release):
    root,_,_,_=release
    (root/'pyproject.toml').write_text('[project]\nversion="2.0.0"\n',encoding='utf-8')
    with pytest.raises(ValueError,match='versions differ'):
        MODULE.verify_source(root)
