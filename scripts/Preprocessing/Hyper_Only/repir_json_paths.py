# repair_json_paths.py
import os, json, shutil
from pathlib import Path
from collections import defaultdict

DATA_ROOT = Path(r"D:\\cologne\\RES_NET\\New_Data\\Tissue_Brain")
SPLITS = ["train.json", "validation.json", "test.json"]

# Folders where images live (adjust if different)
SEARCH_DIRS = [DATA_ROOT / "Train", DATA_ROOT / "Validation", DATA_ROOT / "Test"]

def build_basename_index(search_dirs):
    index = defaultdict(list)
    for root in search_dirs:
        if not root.exists(): 
            continue
        for p in root.rglob("*"):
            if p.is_file():
                index[p.name.lower()].append(p.resolve())
    return index

def load_json(p: Path):
    with open(p, "r") as f:
        return json.load(f)

def write_json(p: Path, data):
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    tmp.replace(p)

def repair_dict_json(data: dict, index, split_name: str):
    repaired = {}
    fixed, dropped, kept = 0, 0, 0
    for key, meta in data.items():
        key_norm = key.replace("\\", "/")
        orig_path = Path(key_norm)
        # infer label folder from original path, if present
        key_lower = key_norm.lower()
        want_cls = "bad_cut" if "bad_cut" in key_lower else ("good_cut" if "good_cut" in key_lower else None)

        # If the absolute path already exists relative to DATA_ROOT, keep as-is
        abs_path = (orig_path if orig_path.is_absolute() else (DATA_ROOT / orig_path)).resolve()
        if abs_path.exists():
            # store as relative to DATA_ROOT to prevent future root drift
            rel = abs_path.relative_to(DATA_ROOT)
            repaired[str(rel).replace("\\", "/")] = meta
            kept += 1
            continue

        # Otherwise try to find by basename
        candidates = index[orig_path.name.lower()]
        if len(candidates) == 1:
            rel = candidates[0].relative_to(DATA_ROOT)
            repaired[str(rel).replace("\\", "/")] = meta
            fixed += 1
            continue

        if len(candidates) > 1:
            # Try to disambiguate by desired class folder
            if want_cls:
                cls_cands = [c for c in candidates if want_cls in str(c).lower()]
                if len(cls_cands) == 1:
                    rel = cls_cands[0].relative_to(DATA_ROOT)
                    repaired[str(rel).replace("\\", "/")] = meta
                    fixed += 1
                    continue
            # else: ambiguous, drop
            dropped += 1
            continue

        # No candidates -> drop
        dropped += 1

    print(f"[{split_name}] kept={kept} fixed={fixed} dropped={dropped} total_in={len(data)} total_out={len(repaired)}")
    return repaired

def repair_list_json(data: list, index, split_name: str):
    out = []
    fixed, dropped, kept = 0, 0, 0
    for it in data:
        p = it.get("image_path") or it.get("path")
        if not p:
            dropped += 1
            continue
        p_norm = p.replace("\\", "/")
        orig = Path(p_norm)
        want_cls = "bad_cut" if "bad_cut" in p_norm.lower() else ("good_cut" if "good_cut" in p_norm.lower() else None)

        abs_path = (orig if orig.is_absolute() else (DATA_ROOT / orig)).resolve()
        if abs_path.exists():
            it["image_path"] = str(abs_path)
            out.append(it)
            kept += 1
            continue

        candidates = index[orig.name.lower()]
        if len(candidates) == 1:
            it["image_path"] = str(candidates[0])
            out.append(it)
            fixed += 1
            continue

        if len(candidates) > 1 and want_cls:
            cls_cands = [c for c in candidates if want_cls in str(c).lower()]
            if len(cls_cands) == 1:
                it["image_path"] = str(cls_cands[0])
                out.append(it)
                fixed += 1
                continue

        dropped += 1

    print(f"[{split_name}] kept={kept} fixed={fixed} dropped={dropped} total_in={len(data)} total_out={len(out)}")
    return out

def main():
    # 1) build index
    print("[Index] Scanning dataset directories…")
    index = build_basename_index(SEARCH_DIRS)
    print(f"[Index] Indexed {sum(len(v) for v in index.values())} files (unique basenames: {len(index)})")

    for split in SPLITS:
        p = DATA_ROOT / split
        if not p.exists():
            print(f"[Skip] {p} not found")
            continue

        print(f"[Repair] {p}")
        original = load_json(p)

        # backup
        bak = p.with_suffix(".bak.json")
        if not bak.exists():
            shutil.copy2(p, bak)
            print(f"  - backup -> {bak}")

        if isinstance(original, dict):
            repaired = repair_dict_json(original, index, split)
        elif isinstance(original, list):
            repaired = repair_list_json(original, index, split)
        else:
            print(f"  - Unsupported JSON type: {type(original)}; skipping")
            continue

        write_json(p, repaired)
        print(f"  - wrote repaired JSON to {p}")

    print("Done. Now re-run training.")

if __name__ == "__main__":
    main()
