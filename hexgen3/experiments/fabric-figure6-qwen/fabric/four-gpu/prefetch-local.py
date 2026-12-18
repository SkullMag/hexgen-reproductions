"""Stage one whole pinned Qwen copy using the campaign's verified range downloader."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    spec = importlib.util.spec_from_file_location('campaign_range_fetch', 'stage-ranges.py')
    fetcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetcher)
    revision = 'ec052fda178e241c7c443468d2fa1db6618996be'
    if (fetcher.REPO, fetcher.REVISION) != ('Qwen/Qwen1.5-MoE-A2.7B-Chat', revision):
        raise ValueError('Range downloader disagrees with the pinned checkpoint')
    expected = json.loads(Path('checkpoint-sha256.json').read_text())
    shards = json.loads(Path('range-input.json').read_text())
    weights = {n: h for n, h in expected.items() if n.endswith('.safetensors')}
    if {n: s['sha256'] for n, s in shards.items()} != weights:
        raise ValueError('Range manifest disagrees with the pinned checkpoint digests')
    root = Path('checkpoint')
    snapshot_download(fetcher.REPO, revision=revision, local_dir=root, token=False,
                      allow_patterns=['*.json', 'merges.txt', 'README.md', 'LICENSE'])

    if peers := os.environ.get("HEXGEN_RANGE_PEERS"):
        from prefetch_peers import distribute
        distribute(root,shards,fetcher,json.loads(peers))
        return

    def download(item):
        name, details = item
        path = root / name
        if not path.is_file() or fetcher.sha256(path) != details['sha256']:
            fetcher.fetch_wan(name, details, path)
        print('verified', name, flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, shards.items()))


if __name__ == '__main__':
    main()
