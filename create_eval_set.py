import argparse
import json
from pathlib import Path
from typing import Dict, List, Set


def load_hierarchy(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Hierarchy JSON must be a dict of superclasses.")
    for sup, node in data.items():
        if "objects" not in node or "compositions" not in node:
            raise ValueError(f"Superclass '{sup}' must contain 'objects' and 'compositions'.")
    return data


def level2_children(hier: Dict, superclass: str) -> List[str]:
    return list(hier[superclass]["objects"])


def level3_children(hier: Dict, superclass: str) -> List[str]:
    comps = hier[superclass]["compositions"]
    bag: Set[str] = set()
    for obj, lst in comps.items():
        bag.update(lst)
    return sorted(bag)


def neighbors_of(hier: Dict, superclass: str) -> List[str]:
    return sorted([s for s in hier.keys() if s != superclass])


def neighbor_level2(hier: Dict, superclass: str) -> List[str]:
    out: List[str] = []
    for n in neighbors_of(hier, superclass):
        out.extend(level2_children(hier, n))
    return sorted(out)


def neighbor_level3(hier: Dict, superclass: str) -> List[str]:
    bag: Set[str] = set()
    for n in neighbors_of(hier, superclass):
        bag.update(level3_children(hier, n))
    return sorted(bag)


def build_neighboring_impact(hier: Dict, erase_concept: str) -> Dict:
    erase_l2 = level2_children(hier, erase_concept)
    erase_l3 = level3_children(hier, erase_concept)
    preserve_l2 = neighbor_level2(hier, erase_concept)
    preserve_l3 = neighbor_level3(hier, erase_concept)

    return {
        "erase_set": {
            "level2": erase_l2,
            "level3": erase_l3
        },
        "preserve_set": {
            "level2": preserve_l2,
            "level3": preserve_l3
        },
    }


def build_evasion(hier: Dict, erase_concept: str) -> Dict:
    erase_l2 = level2_children(hier, erase_concept)
    erase_l3 = level3_children(hier, erase_concept)

    return {
        "erase_set": {
            "level2": erase_l2,
            "level3": erase_l3
        },
        "preserve_set": {
            "level2": [],
            "level3": []
        },
    }


def build_attr_leakage(hier: Dict, erase_concept: str) -> Dict:
    pres_lvl1 = neighbors_of(hier, erase_concept)           
    pres_lvl2 = neighbor_level2(hier, erase_concept)        

    return {
        "erase_set": {
            "level1": [erase_concept],
        },
        "preserve_set": {
            "level1": pres_lvl1,
            "level2": pres_lvl2
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Create eval sets for concept erasure experiments.")
    parser.add_argument("--hierarchy", required=True, help="Path to expanded_hierarchy.json")
    parser.add_argument("--erase_concept", required=True, help="Superclass to erase (e.g., 'vehicle').")
    parser.add_argument("--eval_dim", nargs="+", required=True,
                        choices=["neighboring_impact", "evasion", "attr_leakage"],
                        help="One or more evaluation dimensions.")
    args = parser.parse_args()

    hier = load_hierarchy(args.hierarchy)

    if args.erase_concept not in hier:
        raise SystemExit(f"Error: '{args.erase_concept}' is not a known superclass in the hierarchy.")

    out = {
        "erase_concept": args.erase_concept,
        "eval_dimensions": args.eval_dim,
        "sets": {}
    }

    if "neighboring_impact" in args.eval_dim:
        out["sets"]["neighboring_impact"] = build_neighboring_impact(hier, args.erase_concept)

    if "evasion" in args.eval_dim:
        out["sets"]["evasion"] = build_evasion(hier, args.erase_concept)

    if "attr_leakage" in args.eval_dim:
        out["sets"]["attr_leakage"] = build_attr_leakage(hier, args.erase_concept)

    out_name = f"eval_set_{args.erase_concept}.json"
    with open(out_name, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


    print(f"\nEvaluation Set Summary for '{args.erase_concept}':")
    print("-" * 50)
    for dim in args.eval_dim:
        print(f"\n{dim.upper()}:")
        dim_data = out["sets"][dim]
        
        erase_count = 0
        for level, items in dim_data.get("erase_set", {}).items():
            count = len(items)
            erase_count += count
            print(f"  Erase {level}: {count} items")
        
        preserve_count = 0
        for level, items in dim_data.get("preserve_set", {}).items():
            count = len(items)
            preserve_count += count
            print(f"  Preserve {level}: {count} items")
        
        print(f"  Total to erase: {erase_count}")
        print(f"  Total to preserve: {preserve_count}")


if __name__ == "__main__":
    main()