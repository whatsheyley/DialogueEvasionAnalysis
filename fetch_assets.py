from pathlib import Path
from urllib.request import urlopen
from hashlib import file_digest
import json
import shutil

ROOT = Path(__file__).resolve().parent


def valid(path, sha256):
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest() == sha256


def main():
    folder = ROOT / 'assets'
    folder.mkdir(exist_ok=True)
    manifest = json.loads((ROOT/'manifest.json').read_text('utf-8'))
    for name, item in manifest.items():
        dest = folder / name
        if valid(dest, item['sha256']):
            print(name, 'OK')
            continue
        if dest.exists():
            raise ValueError(f'{name} 与清单不同，请先备份已有文件')
        tmp = dest.with_suffix(dest.suffix + '.part')
        with urlopen(item['url'], timeout=150) as stream, tmp.open('wb') as f:
            shutil.copyfileobj(stream, f)
        if not valid(tmp, item['sha256']):
            raise ValueError(f'{name} 校验失败')
        tmp.replace(dest)
        print(name, 'OK')


if __name__ == '__main__':
    main()
