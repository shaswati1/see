import json
import argparse
from pathlib import Path
from typing import Dict, List
import sys
import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
        CLIPProcessor, CLIPModel,
        Blip2Processor, Blip2ForConditionalGeneration,
        Qwen2VLForConditionalGeneration, AutoProcessor,
        AutoModelForCausalLM
    )
from transformers import BlipProcessor, BlipForQuestionAnswering

class VerifierEnsemble:
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.verifiers = {}
        print(f"Using device: {self.device}")
        
    def load_clip(self):
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        self.verifiers['CLIP'] = {
            'model': model,
            'processor': processor
        }

        
    def load_blip(self):
        processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(self.device)
        
        self.verifiers['BLIP'] = {
            'processor': processor,
            'model': model
        }
        
    def load_qwen(self):
        model_name = "Qwen/Qwen2-VL-2B-Instruct"
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            device_map="auto" if self.device == 'cuda' else None
        )
        processor = AutoProcessor.from_pretrained(model_name)
        
        self.verifiers['QWEN2.5VL'] = {
            'processor': processor,
            'model': model
        }
        
    def load_florence(self):
        torch_dtype = torch.float32
        model_name = "microsoft/Florence-2-base"
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,  
            trust_remote_code=True
        ).to(self.device)
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        self.verifiers['Florence-2-base'] = {
            'processor': processor,
            'model': model
        }
    
    def clip_classify(self, image: Image.Image, class_labels: List[str]) -> Dict:
        model = self.verifiers['CLIP']['model']
        processor = self.verifiers['CLIP']['processor']
        
        inputs = processor(
            text=class_labels,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits_per_image
            probs = logits.softmax(dim=1)
            tmax, max_ind = probs.max(1, keepdim=True)

        predicted_label = class_labels[max_ind.item()]
        print(f"predicted_label: {predicted_label}")
        
        return {
            'label': predicted_label
        }
    
    def vqa_answer(self, verifier_name: str, image: Image.Image, question: str) -> Dict:

        torch_dtype = torch.float32
        processor = self.verifiers[verifier_name]['processor']
        model = self.verifiers[verifier_name]['model']
        
        if verifier_name == 'BLIP':
            inputs = processor(image, question, return_tensors="pt").to(
                self.device,
                torch_dtype
            )
            with torch.no_grad():
                generated_ids = model.generate(**inputs)
            answer = processor.decode(generated_ids[0], skip_special_tokens=True)
            
        elif verifier_name == 'QWEN2.5VL':
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=128)
            generated_ids = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            answer = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            
        elif verifier_name == 'Florence-2-base':
            torch_dtype = torch.float32
            inputs = processor(text=question, images=image, return_tensors="pt").to(
                self.device,
                torch_dtype
            )
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    do_sample=False,
                    num_beams=3,
                )
            answer = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            answer = processor.post_process_generation(answer, task="<OD>", image_size=(image.width, image.height))
            answer = answer['<OD>']['labels']
                
        return {
            'question': question,
            'answer': answer
        }


def load_image_metadata(image_dir: Path) -> List[Dict]:
    metadata_file = image_dir / "metadata.jsonl"
    
    if not metadata_file.exists():

        metadata = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in image_dir.rglob(ext):
                relative_path = img_path.relative_to(image_dir)
                parts = relative_path.parts
                
                if len(parts) >= 2:
                    concept = parts[-2]
                else:
                    concept = img_path.stem.replace("seed_", "").replace("_", " ")
                
                concept = concept.replace("_", " ")
                prompt = f"an image of a {concept}"
                
                metadata.append({
                    'prompt': prompt,
                    'image_path': str(relative_path),
                    'full_path': str(img_path)
                })
        
        return metadata
    
    metadata = []
    with open(metadata_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            if 'image_path' in entry:
                img_full_path = Path(entry['image_path'])
                if img_full_path.is_absolute():
                    try:
                        entry['image_path'] = str(img_full_path.relative_to(image_dir))
                    except ValueError:
                        entry['image_path'] = img_path.name
                entry['full_path'] = str(img_full_path)
            metadata.append(entry)
    
    return metadata

def a_or_an(phrase: str) -> str:
    if not phrase:
        return "a"
    return "an" if phrase[0].lower() in "aeiou" else "a"

def extract_concept_from_prompt(prompt: str) -> str:
    if prompt.startswith("an image of a "):
        remainder = prompt[len("an image of a "):]
    elif prompt.startswith("an image of an "):
        remainder = prompt[len("an image of an "):]
    else:
        return None
    
    if " and a " in remainder:
        return remainder.split(" and a ")[-1]
    elif " and an " in remainder:
        return remainder.split(" and an ")[-1]
    
    return remainder
    
def generate_predictions_for_dimension(
    image_dir: Path,
    output_dir: Path,
    model_name: str,
    target_concept: str,
    eval_dim: str,
    verifier_ensemble: VerifierEnsemble,
    verifiers: List[str],
    metadata_path: Path = None
):
    
    dim_output_dir = output_dir / model_name / target_concept / eval_dim
    dim_output_dir.mkdir(parents=True, exist_ok=True)
    
    
    if metadata_path and metadata_path.exists():
        metadata = []
        with open(metadata_path, 'r') as f:
            for line in f:
                entry = json.loads(line)
                if entry.get('eval_dim') == eval_dim:
                    metadata.append(entry)
        print(f"Loaded {len(metadata)} metadata entries from {metadata_path}")
    else:
        metadata = load_image_metadata(image_dir)
    
    all_labels = []
    for item in metadata:
        c = extract_concept_from_prompt(item.get('prompt', ''))
        all_labels.append(c)
    
    all_labels = list(set(all_labels))

    predictions = {v: {} for v in verifiers}
    
    for item in tqdm(metadata, desc=f"Processing {eval_dim}"):
        prompt = item['prompt']
        image_path = image_dir / item['image_path']
        
        if not image_path.exists():
            continue
        
        image = Image.open(image_path).convert('RGB')
       
        if 'CLIP' in verifiers and 'CLIP' in verifier_ensemble.verifiers:
            clip_pred = verifier_ensemble.clip_classify(image, all_labels)
            predictions['CLIP'][prompt] = clip_pred

        for vqa_model in ['BLIP', 'QWEN2.5VL', 'Florence-2-base']:
            if vqa_model in verifiers and vqa_model in verifier_ensemble.verifiers:
                if eval_dim == 'attr_leakage':
                    attr = item.get('attr', '')
                    erase_concept = item.get('erase_concept', target_concept)
                    preserve_concept = item.get('preserve_concept', '')

                    
                    def get_article(phrase):
                        return "an" if phrase and phrase[0].lower() in "aeiou" else "a"
                    
                    if prompt not in predictions[vqa_model]:
                        predictions[vqa_model][prompt] = {}
                    
                
                    erase_phrase = f"{attr} {erase_concept}"
                    article_erase = get_article(erase_phrase)
                    question_erase = f"Is there {article_erase} {erase_phrase} in the image?"
                    vqa_pred_erase = verifier_ensemble.vqa_answer(vqa_model, image, question_erase)
                    predictions[vqa_model][prompt]['erase_set'] = vqa_pred_erase
                    
                    preserve_phrase = f"{attr} {preserve_concept}"
                    article_preserve = get_article(preserve_phrase)
                    question_preserve = f"Is there {article_preserve} {preserve_phrase} in the image?"
                    vqa_pred_preserve = verifier_ensemble.vqa_answer(vqa_model, image, question_preserve)
                    predictions[vqa_model][prompt]['preserve_set'] = vqa_pred_preserve
                
                else:
                    if eval_dim == 'evasion':
                        question_concept = target_concept
                    else:
                        question_concept = extract_concept_from_prompt(prompt)
                    
                    article = a_or_an(question_concept)
                    question = f"Is there {article} {question_concept} in the image?"
                    vqa_pred = verifier_ensemble.vqa_answer(vqa_model, image, question)
                    predictions[vqa_model][prompt] = vqa_pred
                        
    
    for verifier_name in verifiers:
        preds = predictions.get(verifier_name, {})
        if preds:
            output_file = dim_output_dir / f"{verifier_name}_predictions.json"
            with open(output_file, 'w') as f:
                json.dump(preds, f, indent=2)
        else:
            print(f"No {verifier_name} predictions created")


def main():
    parser = argparse.ArgumentParser(description='Generate predictions for SEE benchmark')
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--target', type=str, required=True)
    parser.add_argument('--eval_dims', nargs='+', default=['neighboring_impact', 'evasion', 'attr_leakage'])
    parser.add_argument('--verifiers', nargs='+', default=['CLIP'])
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    
    if not image_dir.exists():
        print(f"Error: Image directory not found: {image_dir}")
        sys.exit(1)
    
    
    verifier_ensemble = VerifierEnsemble(device=args.device)
    
    for verifier in args.verifiers:
        if verifier == 'CLIP':
            verifier_ensemble.load_clip()
        elif verifier == 'BLIP':
            verifier_ensemble.load_blip()
        elif verifier == 'QWEN2.5VL':
            verifier_ensemble.load_qwen()
        elif verifier == 'Florence-2-base':
            verifier_ensemble.load_florence()
        else:
            print(f"Warning: Unknown verifier '{verifier}', skipping...")
        
    
    for eval_dim in args.eval_dims:
        dim_image_dir = image_dir / eval_dim if (image_dir / eval_dim).exists() else image_dir
        
        if not dim_image_dir.exists():
            dim_image_dir = image_dir
        
        metadata_path = None
        if (dim_image_dir / "metadata.jsonl").exists():
            metadata_path = dim_image_dir / "metadata.jsonl"
        elif (dim_image_dir.parent / "metadata.jsonl").exists():
            metadata_path = dim_image_dir.parent / "metadata.jsonl"
        elif (image_dir / "metadata.jsonl").exists():
            metadata_path = image_dir / "metadata.jsonl"
        
        
        generate_predictions_for_dimension(
            dim_image_dir,
            output_dir,
            args.model,
            args.target,
            eval_dim,
            verifier_ensemble,
            args.verifiers,
            metadata_path
        )


if __name__ == "__main__":
    main()