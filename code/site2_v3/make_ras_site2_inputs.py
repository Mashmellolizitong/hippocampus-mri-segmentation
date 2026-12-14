import glob
import os

import nibabel as nib

SRC = "/path/to/workspace/submission_b/inputs/501_all"
DST = "/path/to/workspace/submission_b/inputs/site2_ras"


def main():
    os.makedirs(DST, exist_ok=True)
    count = 0
    for path in sorted(glob.glob(os.path.join(SRC, "s2_*_0000.nii.gz"))):
        image = nib.load(path)
        ras = nib.as_closest_canonical(image)
        nib.save(ras, os.path.join(DST, os.path.basename(path)))
        count += 1
    print("converted", count)


if __name__ == "__main__":
    main()
