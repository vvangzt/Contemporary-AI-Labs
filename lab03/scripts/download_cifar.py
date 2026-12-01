from __future__ import annotations

import argparse
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm


URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
EXPECTED_SIZE = 170_498_071
CHUNK_SIZE = 1024 * 1024


def get_remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else EXPECTED_SIZE


def download_segment(
    url: str, start: int, end: int, part_path: Path, retries: int = 4
) -> Path:
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status not in (200, 206):
                    raise RuntimeError(f"HTTP {response.status}")
                with open(part_path, "wb") as f:
                    shutil.copyfileobj(response, f, length=CHUNK_SIZE)
            expected = end - start + 1
            actual = part_path.stat().st_size
            if actual != expected:
                raise RuntimeError(
                    f"short segment: expected {expected}, got {actual}"
                )
            return part_path
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            if attempt == retries:
                raise
            print(f"segment {start}-{end} retry {attempt}: {exc}")
            time.sleep(2 * attempt)
    return part_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Segmented CIFAR-10 download")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--connections", type=int, default=8)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / "cifar-10-python.tar.gz"
    extracted = data_dir / "cifar-10-batches-py"

    if extracted.exists():
        print(f"Already extracted: {extracted}")
        return

    total_size = get_remote_size(URL)
    if total_size != EXPECTED_SIZE:
        print(f"Warning: remote size {total_size}, expected {EXPECTED_SIZE}")

    existing = destination.stat().st_size if destination.exists() else 0
    if existing > total_size:
        raise SystemExit("Existing file is larger than remote file")
    if existing == total_size:
        print(f"Already downloaded: {destination} ({existing} bytes)")
    else:
        print(
            f"Resuming at {existing / 1e6:.1f} MB / {total_size / 1e6:.1f} MB "
            f"with {args.connections} connections"
        )
        remaining = total_size - existing
        segment_size = (remaining + args.connections - 1) // args.connections
        ranges = []
        for i in range(args.connections):
            start = existing + i * segment_size
            end = min(total_size - 1, start + segment_size - 1)
            if start <= end:
                ranges.append((i, start, end))

        part_paths: list[Path] = []
        with ThreadPoolExecutor(max_workers=args.connections) as executor:
            futures = {
                executor.submit(
                    download_segment,
                    URL,
                    start,
                    end,
                    data_dir / f".cifar_part_{i}",
                ): (i, start, end)
                for i, start, end in ranges
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="segments"
            ):
                part_paths.append(future.result())

        with open(destination, "ab") as f:
            for part_path in sorted(part_paths, key=lambda p: int(p.stem.split("_")[-1])):
                with open(part_path, "rb") as part:
                    shutil.copyfileobj(part, f, length=CHUNK_SIZE)
                part_path.unlink()

        actual_size = destination.stat().st_size
        if actual_size != total_size:
            raise SystemExit(
                f"Download size mismatch: {actual_size} != {total_size}"
            )
        print(f"Download complete: {destination} ({actual_size} bytes)")

    print("Extracting...")
    with tarfile.open(destination, "r:gz") as tar:
        tar.extractall(path=data_dir, filter="data")
    print(f"Extracted to {extracted.resolve()}")


if __name__ == "__main__":
    main()
