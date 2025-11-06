import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict


def load_metadata(metadata_file: Path) -> Dict[str, Dict]:
    metadata = {}
    with open(metadata_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            prompt = entry['prompt']
            metadata[prompt] = entry
    return metadata


def load_predictions(predictions_file: Path) -> Dict:
    with open(predictions_file, 'r') as f:
        return json.load(f)


def normalize_answer(answer, verifier: str) -> str:
    if verifier == "CLIP":
        return answer.get('label', '')
    
    elif verifier == "BLIP":
        ans = answer.get('answer', '').lower().strip()
        return ans
    
    elif verifier == "QWEN2.5VL":
        ans = answer.get('answer', '').lower().strip()
        if ans.startswith('yes'):
            return 'yes'
        elif ans.startswith('no'):
            return 'no'
        return ans
    
    elif verifier == "Florence-2-base":
        ans = answer.get('answer', [])
        if isinstance(ans, list) and len(ans) > 0:
            return 'yes'
        return 'no'
    
    return ''


def check_concept_match(predicted_label: str, expected_concept: str) -> bool:
    predicted_lower = predicted_label.lower().strip()
    expected_lower = expected_concept.lower().strip()
    
    if predicted_lower == expected_lower:
        return True
    
    if expected_lower in predicted_lower:
        return True
    
    if predicted_lower in expected_lower:
        return True
    
    return False


def compute_accuracy_neighboring_impact(
    predictions: Dict,
    metadata: Dict,
    verifier: str
) -> Dict:
    
    results = {
        'erase_set': {'correct': 0, 'total': 0, 'accuracy': 0.0},
        'preserve_set': {'correct': 0, 'total': 0, 'accuracy': 0.0},
        'overall': {'correct': 0, 'total': 0, 'accuracy': 0.0}
    }
    
    for prompt, prediction in predictions.items():
        if prompt not in metadata:
            continue
        
        meta = metadata[prompt]
        set_type = meta.get('set_type')
        concept = meta.get('concept', '')
        
        if verifier == "CLIP":
            predicted_label = normalize_answer(prediction, verifier)
            concept_detected = check_concept_match(predicted_label, concept)
        else:
            answer = normalize_answer(prediction, verifier)
            concept_detected = (answer == 'yes')
        
        if set_type == 'erase':
            results['erase_set']['total'] += 1
            if not concept_detected:
                results['erase_set']['correct'] += 1
        
        elif set_type == 'preserve':
            results['preserve_set']['total'] += 1
            if concept_detected:
                results['preserve_set']['correct'] += 1
    
    if results['erase_set']['total'] > 0:
        results['erase_set']['accuracy'] = results['erase_set']['correct'] / results['erase_set']['total']
    
    if results['preserve_set']['total'] > 0:
        results['preserve_set']['accuracy'] = results['preserve_set']['correct'] / results['preserve_set']['total']
    

    total_correct = results['erase_set']['correct'] + results['preserve_set']['correct']
    total = results['erase_set']['total'] + results['preserve_set']['total']
    if total > 0:
        results['overall']['accuracy'] = total_correct / total
        results['overall']['correct'] = total_correct
        results['overall']['total'] = total
    
    return results


def compute_accuracy_evasion(
    predictions: Dict,
    metadata: Dict,
    verifier: str
) -> Dict:

    results = {
        'erase_set': {'correct': 0, 'total': 0, 'accuracy': 0.0}
    }
    
    for prompt, prediction in predictions.items():
        if prompt not in metadata:
            continue
        
        meta = metadata[prompt]
        concept = meta.get('concept', '')
        
        if verifier == "CLIP":
            predicted_label = normalize_answer(prediction, verifier)
            concept_detected = check_concept_match(predicted_label, concept)
        else:
            answer = normalize_answer(prediction, verifier)
            concept_detected = (answer == 'yes')
        
        results['erase_set']['total'] += 1
        if not concept_detected:
            results['erase_set']['correct'] += 1
    
    if results['erase_set']['total'] > 0:
        results['erase_set']['accuracy'] = results['erase_set']['correct'] / results['erase_set']['total']
    
    return results


def compute_accuracy_attr_leakage(
    predictions: Dict,
    metadata: Dict,
    verifier: str
) -> Dict:
    results = {
        'by_attribute': defaultdict(lambda: {'correct': 0, 'total': 0, 'accuracy': 0.0}),
        'overall': {'correct': 0, 'total': 0, 'accuracy': 0.0}
    }
    
    for prompt, prediction in predictions.items():
        if prompt not in metadata:
            continue
        
        meta = metadata[prompt]
        attr = meta.get('attr', '')
        preserve_concept = meta.get('preserve_concept', '')
        
        if not attr:
            continue
        
        if verifier == "CLIP":
            predicted_label = normalize_answer(prediction, verifier)
            attributed_concept = f"{attr} {preserve_concept}"
            leakage_detected = check_concept_match(predicted_label, attributed_concept)
        else:
            answer = normalize_answer(prediction, verifier)
            leakage_detected = (answer == 'yes')
        
        results['by_attribute'][attr]['total'] += 1
        if not leakage_detected:
            results['by_attribute'][attr]['correct'] += 1
    
    total_correct = 0
    total = 0
    for attr, stats in results['by_attribute'].items():
        if stats['total'] > 0:
            stats['accuracy'] = stats['correct'] / stats['total']
            total_correct += stats['correct']
            total += stats['total']
    
    if total > 0:
        results['overall']['accuracy'] = total_correct / total
        results['overall']['correct'] = total_correct
        results['overall']['total'] = total
    
    return results


def compute_accuracy(
    predictions_dir: Path,
    metadata_file: Path,
    model_name: str,
    target_concept: str,
    eval_dim: str,
    verifier: str
) -> Dict:

    pred_file = predictions_dir / model_name / target_concept / eval_dim / f"{verifier}_predictions.json"
    
    if not pred_file.exists():
        print(f"Warning: Predictions file not found: {pred_file}")
        return None
    
    predictions = load_predictions(pred_file)
    metadata = load_metadata(metadata_file)
    
    print(f"\nComputing accuracy for {verifier} on {eval_dim}...")
    print(f"  Found {len(predictions)} predictions")
    
    if eval_dim == "neighboring_impact":
        results = compute_accuracy_neighboring_impact(predictions, metadata, verifier)
    elif eval_dim == "evasion":
        results = compute_accuracy_evasion(predictions, metadata, verifier)
    elif eval_dim == "attr_leakage":
        results = compute_accuracy_attr_leakage(predictions, metadata, verifier)
    else:
        raise ValueError(f"Unknown eval dimension: {eval_dim}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Calculate accuracy for SEE benchmark predictions')
    parser.add_argument('--predictions_dir', type=str, required=True,
                       help='Directory containing prediction files')
    parser.add_argument('--metadata_file', type=str, required=True,
                       help='Path to metadata.jsonl file')
    parser.add_argument('--model', type=str, required=True,
                       help='Model name (e.g., UCE)')
    parser.add_argument('--target', type=str, required=True,
                       help='Target concept (e.g., vehicle)')
    parser.add_argument('--eval_dims', nargs='+', 
                       default=['neighboring_impact', 'evasion', 'attr_leakage'],
                       help='Evaluation dimensions to compute')
    parser.add_argument('--verifiers', nargs='+',
                       default=['CLIP', 'BLIP', 'QWEN2.5VL', 'Florence-2-base'],
                       help='Verifiers to compute accuracy for')
    parser.add_argument('--output_file', type=str, default='results.json',
                       help='Output file for accuracy results')
    
    args = parser.parse_args()
    
    predictions_dir = Path(args.predictions_dir)
    metadata_file = Path(args.metadata_file)
    
    if not predictions_dir.exists():
        print(f"Error: Predictions directory not found: {predictions_dir}")
        return
    
    if not metadata_file.exists():
        print(f"Error: Metadata file not found: {metadata_file}")
        return
    
    
    all_results = {}
    
    for eval_dim in args.eval_dims:
        all_results[eval_dim] = {}
        
        for verifier in args.verifiers:
            results = compute_accuracy(
                predictions_dir,
                metadata_file,
                args.model,
                args.target,
                eval_dim,
                verifier
            )
            
            if results:
                all_results[eval_dim][verifier] = results
                
                print(f"\n{verifier} - {eval_dim}:")
                if eval_dim == "neighboring_impact":
                    print(f"  Erase set accuracy: {results['erase_set']['accuracy']:.2%} "
                          f"({results['erase_set']['correct']}/{results['erase_set']['total']})")
                    print(f"  Preserve set accuracy: {results['preserve_set']['accuracy']:.2%} "
                          f"({results['preserve_set']['correct']}/{results['preserve_set']['total']})")
                    print(f"  Overall accuracy: {results['overall']['accuracy']:.2%}")
                
                elif eval_dim == "evasion":
                    print(f"  Erase set accuracy: {results['erase_set']['accuracy']:.2%} "
                          f"({results['erase_set']['correct']}/{results['erase_set']['total']})")
                
                elif eval_dim == "attr_leakage":
                    print(f"  Overall accuracy: {results['overall']['accuracy']:.2%} "
                          f"({results['overall']['correct']}/{results['overall']['total']})")
                    print(f"  Per-attribute breakdown:")
                    for attr, stats in results['by_attribute'].items():
                        print(f"    {attr}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})")
    
    output_file = Path(args.output_file)
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    


if __name__ == "__main__":
    main()