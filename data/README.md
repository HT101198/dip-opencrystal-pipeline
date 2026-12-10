# Data

| Folder | Tracked in git? | Content |
|---|---|---|
| `data/raw/` | no (git-ignored) | The real OpenCrystalData Dataset-3 download goes here. |
| `data/sample/` | only if you create and commit it | Optional 3-image sample made by `scripts/make_sample_subset.py`. |

Expected layout under `data/raw/polystyrene/`:

    PolyS.json                          COCO annotation file (passed with --coco-json)
    PolyS/PS150_1wt/<id>.png            1360 x 1024 grayscale photographs, 100 per folder
    PolyS/PS150_2wt/<id>.png
    ...

Images may sit anywhere below `--data`; each JSON `file_name` (for example `PolyS/PS500_3.3wt/1586.png`) is matched
on its folder and file name, because the same file name occurs in several folders. If the image for an entry is not on
disk, the entry is ignored and counted in the first line the program prints.

See the main README for how to obtain the data and what it contains. Real data is never committed to this repository.
