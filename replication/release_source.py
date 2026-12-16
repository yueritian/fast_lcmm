"""Release-source verification and checks for compatible saved fits."""
from pathlib import Path
import hashlib
import json
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest_path(root=ROOT):
    root = Path(root)
    released = root/'replication/RELEASE_SOURCE.json'
    return released if released.is_file() else root/'replication/CURRENT_RELEASE_SOURCE.json'


def verify_source(root=ROOT):
    """Reject missing, changed or unlisted source; never infer compatibility."""
    root = Path(root)
    manifest = json.loads(manifest_path(root).read_text('utf-8-sig'))
    declared = manifest.get('source_sha256', manifest['engine_sha256'])
    if 'source_sha256' in manifest:
        actual = {p.relative_to(root).as_posix() for p in (root/'src/fast_lcmm').rglob('*.py')}
        if actual != set(declared):
            raise ValueError('Release source file set differs from its manifest')
    for name, expected in declared.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or _digest(path.read_bytes()) != expected:
            raise ValueError('Release source checksum differs: '+name)
    version = tomllib.loads((root/'pyproject.toml').read_text('utf-8'))['project']['version']
    if version != manifest['version']:
        raise ValueError('Package and release manifest versions differ')
    return manifest


def verify_fitting_reference(expected, root=ROOT):
    """Match saved fit hashes; reconstruct the exact reference before accepting a fit.

    New post-fit modules can be absent from old fit manifests. Every original
    fitting file must be present, and no numerical source difference is allowed.
    """
    root = Path(root)
    release = verify_source(root)
    baseline = json.loads((root/'replication/CURRENT_RELEASE_SOURCE.json').read_text('utf-8-sig'))
    expected_by_name = {Path(p).name: h for p, h in expected.items()}
    if len(expected_by_name) != len(expected):
        raise ValueError('Ambiguous saved-source file names')
    baseline_names = {Path(p).name for p in baseline['engine_sha256']}
    release_files = {Path(p).name: p for p in release['engine_sha256']}
    if set(expected_by_name) not in (baseline_names, set(release_files)):
        raise ValueError('Saved-source file set differs from an accepted fitting layout')
    compatibility = release.get('version_metadata_compatibility', {})
    adjusted = []
    encoded = []
    if 'encoding_sha256' in release:
        if _digest((root/'replication/ENCODING.json').read_bytes()) != release['encoding_sha256']:
            raise ValueError('Encoding map checksum differs')
        if __package__:
            from .encoding_provenance import previous_bytes
        else:
            from encoding_provenance import previous_bytes
    for name, expected_hash in expected_by_name.items():
        relative = release_files[name]
        data = (root/relative).read_bytes()
        if _digest(data) == expected_hash:
            continue
        if 'encoding_sha256' in release:
            previous = previous_bytes(relative, data, root)
            if previous != data:
                if relative != compatibility.get('path'):
                    encoded.append(relative)
                data = previous
                if _digest(data) == expected_hash:
                    if relative == compatibility.get('path'):
                        adjusted.append(relative)
                    continue
        permitted = {compatibility.get('reference_sha256'): compatibility.get('reference_version')}
        permitted.update(release.get('previous_entry_points', {}))
        if relative != compatibility.get('path') or expected_hash not in permitted:
            raise ValueError('Saved fitting source differs: '+name)
        current = ('__version__ = "'+release.get('encoding_reference_version', release['version'])+'"').encode()
        reference = ('__version__ = "'+permitted[expected_hash]+'"').encode()
        if data.count(current) != 1 or _digest(data.replace(current, reference, 1)) != expected_hash:
            raise ValueError('Difference is not limited to version metadata: '+name)
        adjusted.append(relative)
    return dict(release_version=release['version'], reference_files=len(expected),
                encoding_differences=encoded, metadata_only_differences=adjusted, numerical_fitting_sources_match=True)
