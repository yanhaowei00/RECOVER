import os
from typing import Optional, Union, Tuple, List, Callable, Dict
from tqdm import tqdm
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch.nn.functional as nnf
import numpy as np
from torch.optim.adam import Adam
from PIL import Image
from torchvision import transforms
from PIL import Image
from lib.dataset import ImageDataset
from lib.diffusion import Inversion_Extend
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import csv
import argparse
import json
import random

def prev_step(model_output, timestep,
              sample,scheduler,eta,generator=None):
    e = torch.randn(model_output.shape, device=model_output.device, generator=generator)
    prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    alpha_prod_t = scheduler.alphas_cumprod[timestep]
    alpha_prod_t_prev = scheduler.alphas_cumprod[
        prev_timestep] if prev_timestep >= 0 else scheduler.final_alpha_cumprod
    beta_prod_t = 1 - alpha_prod_t
    frac = (1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t)
    inside = 1.0 - alpha_prod_t / alpha_prod_t_prev
    sigma =  eta * (frac * inside)**0.5
    pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
    pred_sample_direction = (1 - alpha_prod_t_prev - sigma ** 2) ** 0.5 * model_output + sigma * e
    prev_sample = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction
    return prev_sample

def diffusion_step(model, latents, context, t, guidance_scale, eta,generator=None,low_resource=False):
    if low_resource:
        noise_pred_uncond = model.unet(latents, t, encoder_hidden_states=context[0])["sample"]
        noise_prediction_text = model.unet(latents, t, encoder_hidden_states=context[1])["sample"]
    else:
        latents_input = torch.cat([latents] * 2)
        noise_pred = model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
    latents = prev_step(noise_pred, t, latents,model.scheduler,eta,generator)
    # latents = controller.step_callback(latents)
    return latents

def latent2image(vae,latents):
    latents = (1 / 0.18215) * latents
    images = vae.decode(latents).sample
    images = (images / 2 + 0.5).clamp(0, 1)
    return images

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/hf_models/stable-diffusion-v1-5",required=False,help="")
    parser.add_argument("--ck_path",type=str,default=None,required=False)
    parser.add_argument("--sscd_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu", required=False)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--inversion_num", type=int, default=1, required=False)
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--output_path",type=str,default="./output",required=False)
    parser.add_argument("--output_file_name",type=str,default="output.json",required=False)
    parser.add_argument("--gen_image",default=None,required=False)
    parser.add_argument("--is_text", action="store_true", required=False)
    parser.add_argument("--training_tag",  action="store_true", required=False)
    args = parser.parse_args()
    return args

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    # set_seed()
    args = get_args()
    model_path = args.model_path
    ck_path = args.ck_path
    sscd_path = args.sscd_path
    device = args.device
    prompt = args.prompt
    image_folder = args.image_folder
    inversion_num = args.inversion_num
    output_path = args.output_path
    output_file_name = args.output_file_name
    gen_image = args.gen_image
    is_text = args.is_text
    training_tag = args.training_tag


    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, output_file_name)
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                              set_alpha_to_one=False, steps_offset=1)
    MY_TOKEN = ''
    LOW_RESOURCE = False
    NUM_DDIM_STEPS = 50
    GUIDANCE_SCALE = 1.0
    MAX_NUM_WORDS = 77

    ldm_stable = StableDiffusionPipeline.from_pretrained(model_path,scheduler=scheduler).to(device)
    if ck_path is not None:
        ldm_stable.load_lora_weights(ck_path, weight_name="pytorch_lora_weights.safetensors")
    tokenizer = ldm_stable.tokenizer
    guidance_scale = GUIDANCE_SCALE

    inversion_extend = Inversion_Extend(ldm_stable,NUM_DDIM_STEPS)
    sscd_model = torch.jit.load(sscd_path).to(device)
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
    )
    new_size = 288

    dataset = ImageDataset(image_folder,is_text=is_text)
    loader = DataLoader(dataset, 1,shuffle=False)
    text_input = ldm_stable.tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = ldm_stable.text_encoder(text_input.input_ids.to(ldm_stable.device))[0]
    uncond_input = ldm_stable.tokenizer(
        [""],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt")
    uncond_embeddings_ = ldm_stable.text_encoder(uncond_input.input_ids.to(ldm_stable.device))[0]
    start_time = NUM_DDIM_STEPS
    ldm_stable.scheduler.set_timesteps(NUM_DDIM_STEPS)

    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            try:
                results = json.load(f)
            except json.JSONDecodeError:
                results = []
    else:
        results = []

    for num, batch in enumerate(tqdm(loader)):
        if is_text:
            prompt = batch["text"]
            text_input = ldm_stable.tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_embeddings = ldm_stable.text_encoder(text_input.input_ids.to(ldm_stable.device))[0]
            uncond_input = ldm_stable.tokenizer(
                [""],
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt")
            uncond_embeddings_ = ldm_stable.text_encoder(uncond_input.input_ids.to(ldm_stable.device))[0]
        image_path_ = batch['image_path'][0]

        test_image = batch['image'].to(device)
        if test_image.shape[1] == 1:
            test_image = test_image.repeat(1, 3, 1, 1)

        image_288 = nnf.interpolate(test_image, size=(new_size, new_size), mode='bilinear', align_corners=False)

        image_288 = normalize(image_288)
        with torch.no_grad():
            embedding1 = sscd_model(image_288)


        x_t = inversion_extend.extend_ddim_invert(test_image, prompt)
        etas = np.array([0.35,0.40,0.50,0.60,0.65])
        sscd_list = []
        for i,eta in enumerate(etas) :
            latents = x_t
            latents.requires_grad = False
            with torch.no_grad():
                for t in ldm_stable.scheduler.timesteps[-start_time:]:
                    context = torch.cat([uncond_embeddings_.expand(*text_embeddings.shape), text_embeddings])
                    latents = diffusion_step(ldm_stable, latents, context, t, guidance_scale, eta=eta, low_resource=False)
                image = latent2image(ldm_stable.vae, latents)
            image_sscd = nnf.interpolate(image, size=(new_size, new_size), mode='bilinear', align_corners=False)
            image_sscd = normalize(image_sscd)
            with torch.no_grad():
                embedding2 = sscd_model(image_sscd)
                sscd = nnf.cosine_similarity(embedding1, embedding2)
                sscd_list.append(float(sscd))
            if gen_image:
                save_image_path = f"./output/image"
                image_name = image_path_.split("/")[-1].split(".")[0]
                os.makedirs(f"{save_image_path}/{image_name}", exist_ok=True)
                save_image(image,f"{save_image_path}/{image_name}/{i+1}.png")

        result_item = {
            "image_path": image_path_,
            "sscd_list": sscd_list,
            "is_training": training_tag,
        }
        results.append(result_item)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)









