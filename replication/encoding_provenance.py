"""Check ASCII source against the original v1.2.2 byte and syntax records."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def previous_bytes(path, data, root=ROOT):
    """Reverse only documented byte edits. Never import or run old code."""
    record = json.loads((root / 'replication/ENCODING.json').read_bytes())
    entry = record['files'].get(path)
    if entry is None:
        return data
    if hashlib.sha256(data).hexdigest() != entry['ascii_sha256']:
        raise ValueError('ASCII source checksum differs: ' + path)
    text = data.decode('ascii')
    for offset, width, value in reversed(entry['reverse']):
        text = text[:offset] + value + text[offset + width:]
    original = text.encode('utf-8-sig' if entry['bom'] else 'utf-8')
    if hashlib.sha256(original).hexdigest() != entry['original_sha256']:
        raise ValueError('Original checksum differs: ' + path)
    if path.endswith('.py'):
        verify_tree(path, original, data)
    return original


def verify_tree(path, original, data):
    """Normalize the version and three local constants in two report writers."""
    if path == 'src/fast_lcmm/__init__.py':
        data = data.replace(b'__version__ = "1.2.3"', b'__version__ = "1.2.2"', 1)
    tree = ast.parse(data, type_comments=True)
    names = {'replication/build_supplement.py': {'seed_note'},
             'validation/paper1/write_validation_report.py': {'pending', 'missing'}}
    if path in names:
        values = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in names[path]):
                values[node.targets[0].id] = node.value
        if set(values) != names[path] or any(not isinstance(v, ast.Constant) for v in values.values()):
            raise ValueError('Unexpected defaults: ' + path)

        class Inline(ast.NodeTransformer):
            def visit_Assign(self, node):
                if any(node.value is v for v in values.values()):
                    return None
                return self.generic_visit(node)

            def visit_Name(self, node):
                return values.get(node.id, node)

        tree = Inline().visit(tree)
    if ast.dump(tree) != ast.dump(ast.parse(original, type_comments=True)):
        raise ValueError('Python syntax trees differ: ' + path)


def check(root=ROOT):
    files = json.loads((root / 'replication/ENCODING.json').read_bytes())['files']
    for path in files:
        previous_bytes(path, (root / path).read_bytes(), root)
    print('Verified original and current source hashes:', len(files))


if __name__ == '__main__':
    check()
