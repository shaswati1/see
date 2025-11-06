import json
from itertools import combinations, product
from collections import OrderedDict
from template import template_dict

class SemanticHierarchy:
    
    def __init__(self, hierarchy, attributes, attr_order=None):
        self.hierarchy = hierarchy
        self.attributes = attributes
        self.attr_order = attr_order or list(attributes.keys())
        self.superclasses = set(hierarchy.keys())
        self.object_to_super = {}
        for superclass, objects in hierarchy.items():
            for obj in objects.keys():
                self.object_to_super[obj] = superclass
    
    def _generate_compositions(self, base_object):
        compositions = []
        attr_groups = self.attr_order
        
        for depth in range(1, len(attr_groups) + 1):
            for chosen_groups in combinations(attr_groups, depth):
                value_lists = [self.attributes[group] for group in chosen_groups]
                
                for values in product(*value_lists):
                    attrs = list(values)
                    composition = ' '.join(attrs) + ' ' + base_object
                    compositions.append(composition)
        
        return sorted(compositions)
    
    def build_full_hierarchy(self):
        expanded = {}
        
        for superclass, objects in self.hierarchy.items():
            expanded[superclass] = {
                "objects": list(objects.keys()),
                "compositions": {}
            }
            
            for obj in objects.keys():
                expanded[superclass]["compositions"][obj] = self._generate_compositions(obj)
        
        return expanded
    
    def get_statistics(self):
        stats = {
            "superclasses": len(self.superclasses),
            "total_objects": sum(len(objs) for objs in self.hierarchy.values()),
            "attribute_groups": len(self.attributes),
            "total_attribute_values": sum(len(vals) for vals in self.attributes.values()),
            "compositions_per_object": 0
        }

        total_combos = 0
        for depth in range(1, len(self.attributes) + 1):
            depth_combos = 0
            for chosen_groups in combinations(self.attr_order, depth):
                group_product = 1
                for group in chosen_groups:
                    group_product *= len(self.attributes[group])
                depth_combos += group_product
            total_combos += depth_combos
        
        stats["compositions_per_object"] = total_combos
        stats["total_unique_concepts"] = (
            stats["superclasses"] + 
            stats["total_objects"] + 
            stats["total_objects"] * stats["compositions_per_object"]
        )
        
        return stats

def main():

    hierarchy = SemanticHierarchy(
        template_dict["hierarchy"],
        template_dict["attributes"],
        template_dict.get("attr_order")
    )
    
    stats = hierarchy.get_statistics()
    print("\nHierarchy Statistics:")
    print(f"  - Superclasses: {stats['superclasses']}")
    print(f"  - Total Objects: {stats['total_objects']}")
    print(f"  - Attribute Groups: {stats['attribute_groups']}")
    print(f"  - Total Attribute Values: {stats['total_attribute_values']}")
    print(f"  - Compositions per Object: {stats['compositions_per_object']}")
    print(f"  - Total Unique Concepts: {stats['total_unique_concepts']:,}")
    
    expanded = hierarchy.build_full_hierarchy()
    output_file = "semantic_hierarchy.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(expanded, f, indent=2, ensure_ascii=False)
    
    
    return expanded, stats

if __name__ == "__main__":
    expanded_hierarchy, statistics = main()