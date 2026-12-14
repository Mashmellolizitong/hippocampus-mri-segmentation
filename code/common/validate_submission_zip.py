import glob
import gzip
import io
import os
import sys
import zipfile

import nibabel as nib
import numpy as np

ZIP = "/path/to/workspace/submission_b/zips/16-1201.zip"
INPUTS = "/path/to/workspace/submission_b/inputs/501_all"


def main():
    inputs = {os.path.basename(p)[:-len("_0000.nii.gz")]: p
              for p in glob.glob(os.path.join(INPUTS, "*_0000.nii.gz"))}
    problems = []
    with zipfile.ZipFile(ZIP) as zf:
        names = set(zf.namelist())
        expected = set()
        for case in inputs:
            site = "site1" if case.startswith("s1_") else "site2"
            expected.add(f"{site}/label/{case}.nii.gz")
        missing = expected - names
        extra = names - expected
        if missing:
            problems.append(f"missing {len(missing)}: {sorted(missing)[:5]}")
        if extra:
            problems.append(f"extra {len(extra)}: {sorted(extra)[:5]}")

        side_violations = []
        empties = []
        single = []
        stats = {"site1": [], "site2": []}
        for case, path in sorted(inputs.items()):
            site = "site1" if case.startswith("s1_") else "site2"
            ref = nib.load(path)
            member = f"{site}/label/{case}.nii.gz"
            with zf.open(member) as fh:
                img = nib.Nifti1Image.from_bytes(gzip.decompress(fh.read()))
            seg = np.asanyarray(img.dataobj)
            if seg.shape != ref.shape:
                problems.append(f"shape mismatch {case}: {seg.shape} vs {ref.shape}")
                continue
            if not np.allclose(img.affine, ref.affine, atol=1e-4):
                problems.append(f"affine mismatch {case}")
            uniq = set(np.unique(seg).tolist())
            if not uniq <= {0, 1, 2}:
                problems.append(f"bad label values {case}: {uniq}")
            if not seg.any():
                empties.append(case)
            if not ((seg == 1).any() and (seg == 2).any()):
                single.append(case)
            xs = ref.affine[0, 0] * np.arange(seg.shape[0]) + ref.affine[0, 3]
            c = {}
            for cls in (1, 2):
                m = seg == cls
                if m.any():
                    c[cls] = float(xs[np.nonzero(m)[0]].mean())
            if 1 in c and 2 in c and c[1] > c[2]:
                side_violations.append(case)
            fg = int((seg > 0).sum())
            stats[site].append(fg)

    report = {
        "files": len(expected),
        "problems": problems,
        "empty": empties,
        "single_sided": single,
        "side_violations": side_violations,
        "site1_fg_voxels_min_median_max": None,
        "site2_fg_voxels_min_median_max": None,
    }
    for site in ("site1", "site2"):
        vals = stats[site]
        if vals:
            report[f"{site}_fg_voxels_min_median_max"] = [
                int(min(vals)), int(np.median(vals)), int(max(vals))
            ]
    import json
    print(json.dumps(report, indent=2))
    if problems or side_violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
