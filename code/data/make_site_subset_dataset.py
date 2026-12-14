#!/usr/bin/env python3
"""Create a smaller nnU-Net dataset containing one acquisition site only.

Images and labels are hard-linked by default, so Dataset502 consumes almost no
additional disk space while leaving the source Dataset501 unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Existing Dataset501 directory")
    parser.add_argument("--target", type=Path, required=True, help="New Dataset502 directory")
    parser.add_argument("--site", default="site1", help="Case prefix to retain")
    args = parser.parse_args()

    images_source = args.source / "imagesTr"
    labels_source = args.source / "labelsTr"
    if not images_source.is_dir() or not labels_source.is_dir():
        raise FileNotFoundError(f"Expected imagesTr and labelsTr under {args.source}")
    if args.target.exists():
        raise FileExistsError(f"Refusing to overwrite existing target: {args.target}")

    images = sorted(images_source.glob(f"{args.site}_*_0000.nii.gz"))
    if not images:
        raise FileNotFoundError(f"No images matching {args.site}_*_0000.nii.gz")
    images_target = args.target / "imagesTr"
    labels_target = args.target / "labelsTr"
    images_target.mkdir(parents=True)
    labels_target.mkdir()

    retained_cases: list[str] = []
    for image in images:
        case = image.name.removesuffix("_0000.nii.gz")
        label = labels_source / f"{case}.nii.gz"
        if not label.exists():
            raise FileNotFoundError(f"Missing label: {label}")
        link_or_copy(image, images_target / image.name)
        link_or_copy(label, labels_target / label.name)
        retained_cases.append(case)

    dataset_json = json.loads((args.source / "dataset.json").read_text(encoding="utf-8"))
    dataset_json["numTraining"] = len(retained_cases)
    dataset_json["name"] = f"Hippocampus{args.site.capitalize()}Only"
    dataset_json["description"] = f"ISICDM 2026 hippocampus segmentation; {args.site} subset"
    (args.target / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")

    source_metadata = json.loads((args.source / "case_metadata.json").read_text(encoding="utf-8"))
    metadata = [item for item in source_metadata if item["case"] in set(retained_cases)]
    (args.target / "case_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(retained_cases)} {args.site} cases in {args.target}")


if __name__ == "__main__":
    main()
