"""Import an MS3 results archive from a saved, executed Colab notebook."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'results' / 'ms3')
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text())
    archives = []
    for cell in notebook['cells']:
        for output in cell.get('outputs', []):
            text = output.get('data', {}).get('text/plain', output.get('text', ''))
            text = ''.join(text)
            match = re.search(r'MS3_ARCHIVE_BEGIN ([a-f0-9]{64})\n([A-Za-z0-9+/=\n]+)\nMS3_ARCHIVE_END', text)
            if match:
                archives.append(match.groups())
    if not archives:
        parser.error('no complete export found; run the export cell and save notebook outputs')
    expected, encoded = archives[-1]
    data = base64.b64decode(''.join(encoded.splitlines()), validate=True)
    if hashlib.sha256(data).hexdigest() != expected:
        parser.error('export checksum mismatch; rerun the export cell and save')
    with ZipFile(io.BytesIO(data)) as archive:
        files = {}
        for name in archive.namelist():
            if not re.fullmatch(r'[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*\.(?:json|jsonl|csv)', name):
                parser.error(f'unexpected archive member: {name}')
            files[name] = archive.read(name)
        args.output.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            path = args.output / name
            if path.exists() and path.read_bytes() != content:
                parser.error(f'{path} differs; choose a separate --output folder')
        for name, content in files.items():
            (args.output / name).write_bytes(content)
    print(f'Imported {len(files)} files to {args.output.resolve()}')


if __name__ == '__main__':
    main()
