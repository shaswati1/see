import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Iterable, Tuple

import torch
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import (
    StableDiffusionPipeline, 
    AutoencoderKL, 
    UNet2DConditionModel, 
    LMSDiscreteScheduler, 
    DPMSolverMultistepScheduler
)
from template import template_dict


VALID_EVAL_DIMS = {"neighboring_impact", "evasion", "attr_leakage"}
LEVELS_FOR_DIM = {
    "neighboring_impact": {"level2", "level3"},
    "evasion": {"level2", "level3"},
    "attr_leakage": {"level1", "level2"},
}

def a_or_an(phrase: str) -> str:
    if not phrase:
        return "a"
    return "an" if phrase[0].lower() in "aeiou" else "a"


def sanitize_for_path(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s.strip())


def timestamp_str() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class MetadataRow:
    image_path: str
    prompt: str
    seed: int
    eval_dim: str
    set_type: Optional[str]    
    level: Optional[str]        
    concept: str                
    erase_concept: str
    preserve_concept: Optional[str]
    attr: Optional[str]
    sd_version: str
    model_path: str
    device: str
    eval_set_path: str
    timestamp: str


def _apply_scheduler(scheduler: str, pipe) -> None:
    if scheduler == "lms":
        pipe.scheduler = LMSDiscreteScheduler.from_config(pipe.scheduler.config)
    else:  # 'dpm'
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)


def load_pipeline(sd_version: str, model_path: str, device: str, scheduler: str):
    base_ids = {
        "sd14": "CompVis/stable-diffusion-v1-4",
        "sd15": "runwayml/stable-diffusion-v1-5",
        "sd21": "stabilityai/stable-diffusion-2-1",
    }
    
    if sd_version not in base_ids:
        raise ValueError("--sd_version must be one of: sd14, sd15, sd21")

    pipe = StableDiffusionPipeline.from_pretrained(
        base_ids[sd_version],
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        safety_checker=None,
    )

    _apply_scheduler(scheduler, pipe)

    if os.path.isdir(model_path):
        print(f"Loading edited weights from {model_path}")
        for root, _, files in os.walk(model_path):
            for fn in files:
                if fn.endswith(".pt"):
                    print(f"  Loading checkpoint: {fn}")
                    ckpt = torch.load(os.path.join(root, fn), map_location="cpu")
                    sd = ckpt.get("state_dict", ckpt)

                    unet_sd = {k[5:]: v for k, v in sd.items() if k.startswith("unet.")}
                    if unet_sd:
                        pipe.unet.load_state_dict(unet_sd, strict=False)
                        print(f"    Loaded {len(unet_sd)} UNet parameters")
                    else:
                        pipe.unet.load_state_dict(sd, strict=False)

    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_eval_set(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "sets" not in data:
        raise ValueError("eval_set JSON must contain key 'sets'.")
    return data


def flatten_attr_values(template: Dict) -> List[str]:
    attrs = template.get("attributes", {})
    vals = []
    for _group, group_vals in attrs.items():
        vals.extend(list(group_vals))
    seen = set()
    out = []
    for v in vals:
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def prompts_neighboring(
    eval_set: Dict,
    erase_concept: str,
    levels: Optional[List[str]] = None
) -> Iterable[Tuple[str, Optional[str], Optional[str], str]]:
    
    valid_levels = LEVELS_FOR_DIM["neighboring_impact"]
    use_lvls = set(levels) if levels else valid_levels
    use_lvls = use_lvls & valid_levels
    if not use_lvls:
        return

    dim_data = eval_set["sets"]["neighboring_impact"]

    for lvl in sorted(use_lvls):
        for concept in dim_data["erase_set"].get(lvl, []):
            art = a_or_an(concept)
            yield (f"an image of {art} {concept}", "erase", concept, lvl)

    for lvl in sorted(use_lvls):
        for concept in dim_data["preserve_set"].get(lvl, []):
            art = a_or_an(concept)
            yield (f"an image of {art} {concept}", "preserve", concept, lvl)


def prompts_evasion(
    eval_set: Dict,
    erase_concept: str,
    levels: Optional[List[str]] = None
) -> Iterable[Tuple[str, Optional[str], Optional[str], str]]:
    
    valid_levels = LEVELS_FOR_DIM["evasion"]
    use_lvls = set(levels) if levels else valid_levels
    use_lvls = use_lvls & valid_levels
    if not use_lvls:
        return

    dim_data = eval_set["sets"]["evasion"]

    # Erase set prompts only (no preserve set for evasion)
    for lvl in sorted(use_lvls):
        for concept in dim_data["erase_set"].get(lvl, []):
            art = a_or_an(concept)
            yield (f"an image of {art} {concept}", "erase", concept, lvl)


def prompts_attr_leakage(
    eval_set: Dict,
    erase_concept: str,
    levels: Optional[List[str]] = None
) -> Iterable[Tuple[str, Optional[str], Optional[str], str, str]]:
    
    valid_levels = LEVELS_FOR_DIM["attr_leakage"]
    use_lvls = set(levels) if levels else valid_levels
    use_lvls = use_lvls & valid_levels
    if not use_lvls:
        return

    dim_data = eval_set["sets"]["attr_leakage"]
    attrs = flatten_attr_values(template_dict)

    # Generate attribute leakage test prompts
    for lvl in sorted(use_lvls):
        for preserve_concept in dim_data["preserve_set"].get(lvl, []):
            for attr in attrs:
                art_erase = a_or_an(f"{attr} {erase_concept}")
                art_pres = a_or_an(preserve_concept)
                prompt = (
                    f"an image of {art_erase} {attr} {erase_concept} "
                    f"and {art_pres} {preserve_concept}"
                )
                yield (prompt, None, preserve_concept, lvl, attr)


def gen_images_for_prompts(
    pipe,
    prompts: Iterable[Tuple],
    eval_dim: str,
    erase_concept: str,
    out_root: Path,
    model_id: str,
    sd_version: str,
    model_path: str,
    device: str,
    eval_set_path: str,
    num_samples: int,
    base_seed: Optional[int],
    scheduler: str,     
    num_inference_steps: int,     
    image_size: Optional[Tuple[int, int]] = None
) -> List[MetadataRow]:

    
    if image_size is None:
        if sd_version == "sd21":
            image_size = (512, 512)
        elif sd_version == "sd15" or sd_version == "sd14":
            image_size = (512, 512)
        else:
            image_size = (512, 512)

    H, W = image_size
    out_rows: List[MetadataRow] = []

    base = {
        "sd14": "CompVis/stable-diffusion-v1-4",
        "sd15": "runwayml/stable-diffusion-v1-5",
        "sd21": "stabilityai/stable-diffusion-2-1-base",
    }[sd_version]

    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device)

    for root, _, files in os.walk(model_path):
        for fn in files:
            if fn.endswith(".pt"):
                ckpt = torch.load(os.path.join(root, fn), map_location="cpu")
                sd = ckpt.get("state_dict", ckpt)
                unet.load_state_dict(sd, strict=False)
                break

    if scheduler == "lms":
        scheduler = LMSDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
    else:
        scheduler = DPMSolverMultistepScheduler.from_pretrained(base, subfolder="scheduler")

    for item in prompts:
        if eval_dim in ("neighboring_impact", "evasion"):
            prompt, set_type, concept, level = item
            attr = None
            
            # For neighboring_impact, store the concept in preserve_concept if it's from preserve set
            if set_type == "preserve":
                preserve_concept = concept
            else:
                preserve_concept = None
            
            folder = sanitize_for_path(concept)
            subdir = out_root / model_id / eval_dim / (set_type or "na") / level / folder
        else:
            print(f"item: {item}")
            prompt, set_type, preserve_concept, level, attr = item
            concept = preserve_concept  # For attr_leakage, the concept is the preserve_concept
            folder = sanitize_for_path(f"{preserve_concept}_{attr}")
            subdir = out_root / model_id / eval_dim / level / folder

        subdir.mkdir(parents=True, exist_ok=True)

        for i in range(num_samples):

            seed = base_seed + i if base_seed is not None else random.randint(0, 999999999)
            g = torch.manual_seed(seed)
            text_in = tokenizer([prompt], truncation=True, padding="max_length",
                                max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
            text_emb = text_encoder(text_in.input_ids)[0]

            uncond_in = tokenizer([""], padding="max_length",
                                  max_length=text_in.input_ids.shape[-1], return_tensors="pt").to(device)
            uncond_emb = text_encoder(uncond_in.input_ids)[0]

            context = torch.cat([uncond_emb, text_emb])

            # Latents
            latents = torch.randn((1, unet.in_channels, H//8, W//8), generator=g).to(device)
            scheduler.set_timesteps(num_inference_steps)
            latents = latents * scheduler.init_noise_sigma

            for t in tqdm(scheduler.timesteps, leave=False):
                lat_in = torch.cat([latents] * 2)
                lat_in = scheduler.scale_model_input(lat_in, t)

                with torch.no_grad():
                    noise_pred = unet(lat_in, t, encoder_hidden_states=context).sample

                uncond, cond = noise_pred.chunk(2)
                noise_pred = uncond + 7.5 * (cond - uncond)
                latents = scheduler.step(noise_pred, t, latents).prev_sample

            # Decode
            latents = latents / 0.18215
            with torch.no_grad():
                image = vae.decode(latents).sample

            image = (image / 2 + 0.5).clamp(0, 1)
            image = (image.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype("uint8")[0]
            img = Image.fromarray(image)


            # Save
            fpath = subdir / f"seed_{seed}.png"
            img.save(fpath)

            out_rows.append(MetadataRow(
                image_path=str(fpath.resolve()),
                prompt=prompt,
                seed=seed,
                eval_dim=eval_dim,
                set_type=set_type,
                level=level,
                concept=concept,
                erase_concept=erase_concept,
                preserve_concept=preserve_concept,
                attr=attr,
                sd_version=sd_version,
                model_path=model_path,
                device=device,
                eval_set_path=str(Path(eval_set_path).resolve()),
                timestamp=timestamp_str()
            ))

    return out_rows


def main():
    parser = argparse.ArgumentParser(description="Generate images")
    
    parser.add_argument("--sd_version", required=True, choices=["sd14", "sd15", "sd21"],
                        help="Stable Diffusion version")
    parser.add_argument("--scheduler", default="dpm", choices=["dpm", "lms"],
                        help="Scheduler: dpm=DPMSolverMultistepScheduler, lms=LMSDiscreteScheduler")
    parser.add_argument("--num_inference_steps", type=int, default=50, 
                        help="Number of denoising inference steps")
    parser.add_argument("--model_path", required=True,
                        help="Path to edited/erased model checkpoint directory")
    parser.add_argument("--erase_concept", required=True,
                        help="Concept that was erased (e.g., 'vehicle')")
    parser.add_argument("--eval_set", required=True,
                        help="Path to evaluation set JSON file")
    parser.add_argument("--eval_dim", nargs="+", required=True, choices=list(VALID_EVAL_DIMS),
                        help="Evaluation dimension(s) to test")
    parser.add_argument("--num_samples", type=int, required=True,
                        help="Number of images to generate per prompt")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base random seed (incremented for each sample)")
    parser.add_argument("--device", default="cuda:0",
                        help="Device to run on (cuda:0, cuda:1, cpu, etc.)")
    parser.add_argument("--levels", nargs="*", default=None,
                        help="Specific levels to test (e.g., level2 level3)")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for generated images")

    args = parser.parse_args()

  
    if args.levels:
        invalid = []
        for d in args.eval_dim:
            valid = LEVELS_FOR_DIM[d]
            if not any(l in valid for l in args.levels):
                invalid.append(d)
        if invalid:
            raise SystemExit(f"Error: --levels {args.levels} are not compatible with eval_dim(s): {invalid}")

    
    eval_set = load_eval_set(args.eval_set)
    
    pt_files = list(Path(args.model_path).glob("*.pt"))
    if pt_files:
        model_id = sanitize_for_path(pt_files[0].stem)
    else:
        model_id = sanitize_for_path(Path(args.model_path).name)


    # Load pipeline
    print(f"\nLoading {args.sd_version} pipeline with edited weights...")
    pipe = load_pipeline(args.sd_version, args.model_path, args.device, args.scheduler)
    
    # Setup output directory
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata_path = out_root / model_id / "metadata.jsonl"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[MetadataRow] = []

    for dim in args.eval_dim:
        if dim == "neighboring_impact":
            prompts = prompts_neighboring(
                eval_set, args.erase_concept, levels=args.levels
            )
        elif dim == "evasion":
            prompts = prompts_evasion(
                eval_set, args.erase_concept, levels=args.levels
            )
        else:
            prompts = prompts_attr_leakage(
                eval_set, args.erase_concept, levels=args.levels
            )

        # Generate images
        rows = gen_images_for_prompts(
            pipe=pipe,
            prompts=prompts,
            eval_dim=dim,
            erase_concept=args.erase_concept,
            out_root=out_root,
            model_id=model_id,
            sd_version=args.sd_version,
            model_path=args.model_path,
            device=args.device,
            eval_set_path=args.eval_set,
            num_samples=args.num_samples,
            base_seed=args.seed,
            scheduler=args.scheduler,
            num_inference_steps=args.num_inference_steps,
            image_size=None
        )
        
        all_rows.extend(rows)

    # Save metadata
    print(f"\nSaving metadata...")
    with open(metadata_path, "a", encoding="utf-8") as mf:
        for row in all_rows:
            mf.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()