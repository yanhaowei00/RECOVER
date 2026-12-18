import torch
from diffusers import StableDiffusionPipeline
import os
from typing import Optional, Union, Tuple, List, Callable, Dict
import numpy as np

class Inversion_Extend:
    def next_step(self, model_output: Union[torch.FloatTensor, np.ndarray], timestep: int,
                  sample: Union[torch.FloatTensor, np.ndarray]):
        e = torch.randn_like(model_output)
        timestep, next_timestep = min(
            timestep - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps, 999), timestep
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep] if timestep >= 0 else self.scheduler.final_alpha_cumprod
        alpha_prod_t_next = self.scheduler.alphas_cumprod[next_timestep]
        kt = alpha_prod_t_next
        # exit()
        #SDE
        # sigma = 0.4* (((1 - alpha_prod_t) / (1 - alpha_prod_t_next)) ** 0.5) * ((1 - alpha_prod_t_next / alpha_prod_t) ** 0.5)
        sigma = 0
        # sigma = kt * ((1-alpha_prod_t_next)**0.5)
        beta_prod_t = 1 - alpha_prod_t
        next_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        next_sample_direction = (1 - alpha_prod_t_next - sigma ** 2) ** 0.5 * model_output + sigma * e
        # next_sample_direction = (1 - alpha_prod_t_next) ** 0.5 * model_output
        next_sample = alpha_prod_t_next ** 0.5 * next_original_sample + next_sample_direction
        return next_sample

    def get_noise_pred_single(self, latents, t, context):
        noise_pred = self.model.unet(latents, t, encoder_hidden_states=context)["sample"]
        return noise_pred

    def get_noise_pred(self, latents, t, is_forward=True, context=None):
        latents_input = torch.cat([latents] * 2)
        if context is None:
            context = self.context
        guidance_scale = 1 if is_forward else GUIDANCE_SCALE
        noise_pred = self.model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
        if is_forward:
            latents = self.next_step(noise_pred, t, latents)
        else:
            latents = self.prev_step(noise_pred, t, latents)
        return latents

    @torch.no_grad()
    def latent2image(self,latents):
        latents = (1 / 0.18215) * latents
        images = self.model.vae.decode(latents).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        return images

    @torch.no_grad()
    def image2latent(self, image):
        latent = self.model.vae.encode(image * 2 - 1)
        latent = 0.18215 * latent.latent_dist.sample()
        return latent


    @torch.no_grad()
    def init_prompt(self, prompt: str):
        uncond_input = self.model.tokenizer(
            [""], padding="max_length", max_length=self.model.tokenizer.model_max_length,
            return_tensors="pt"
        )
        uncond_embeddings = self.model.text_encoder(uncond_input.input_ids.to(self.model.device))[0]
        text_input = self.model.tokenizer(
            [prompt],
            padding="max_length",
            max_length=self.model.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.model.text_encoder(text_input.input_ids.to(self.model.device))[0]
        self.context = torch.cat([uncond_embeddings, text_embeddings])
        self.prompt = prompt

    @torch.no_grad()
    def ddim_loop(self, latent):
        uncond_embeddings, cond_embeddings = self.context.chunk(2)
        all_latent = [latent]
        latent = latent.clone().detach()
        ddim_steps = self.steps
        for i in range(ddim_steps):
            t = self.model.scheduler.timesteps[len(self.model.scheduler.timesteps) - i - 1]
            noise_pred = self.get_noise_pred_single(latent, t, cond_embeddings)
            latent = self.next_step(noise_pred, t, latent)
            all_latent.append(latent)
        return all_latent

    @property
    def scheduler(self):
        return self.model.scheduler

    @torch.no_grad()
    def ddim_inversion(self, image):
        latent = self.image2latent(image)
        image_rec = self.latent2image(latent)
        ddim_latents = self.ddim_loop(latent)
        return image_rec, ddim_latents

    def extend_ddim_invert(self, image: str, prompt: str):
        self.init_prompt(prompt)
        image_gt = image
        # print("DDIM inversion...")
        image_rec, ddim_latents = self.ddim_inversion(image_gt)
        return ddim_latents[-1]

    def __init__(self, model,steps):
        self.model = model
        self.steps = steps
        self.tokenizer = self.model.tokenizer
        self.model.scheduler.set_timesteps(steps)
        self.prompt = None
        self.context = None

class Inversion_Extend_sdxl:
    def next_step(self, model_output: Union[torch.FloatTensor, np.ndarray], timestep: int,
                  sample: Union[torch.FloatTensor, np.ndarray]):
        e = torch.randn_like(model_output)
        timestep, next_timestep = min(
            timestep - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps, 999), timestep
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep] if timestep >= 0 else self.scheduler.final_alpha_cumprod
        alpha_prod_t_next = self.scheduler.alphas_cumprod[next_timestep]
        # kt = alpha_prod_t_next
        # exit()
        #SDE
        # sigma = 0.4* (((1 - alpha_prod_t) / (1 - alpha_prod_t_next)) ** 0.5) * ((1 - alpha_prod_t_next / alpha_prod_t) ** 0.5)
        sigma = 0
        # sigma = kt * ((1-alpha_prod_t_next)**0.5)
        beta_prod_t = 1 - alpha_prod_t
        next_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        next_sample_direction = (1 - alpha_prod_t_next - sigma ** 2) ** 0.5 * model_output + sigma * e
        # next_sample_direction = (1 - alpha_prod_t_next) ** 0.5 * model_output
        next_sample = alpha_prod_t_next ** 0.5 * next_original_sample + next_sample_direction
        return next_sample

    def get_noise_pred_single(self, latents, t, context):
        noise_pred = self.model.unet(latents,
                                     t,
                                     encoder_hidden_states=context,
                                     # cross_attention_kwargs=self.model._cross_attention_kwargs,
                                     added_cond_kwargs=self.added_cond_kwargs)["sample"]
        return noise_pred

    # def get_noise_pred(self, latents, t, is_forward=True, context=None):
    #     latents_input = torch.cat([latents] * 2)
    #     if context is None:
    #         context = self.context
    #     guidance_scale = 1 if is_forward else GUIDANCE_SCALE
    #     noise_pred = self.model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
    #     noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
    #     noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
    #     if is_forward:
    #         latents = self.next_step(noise_pred, t, latents)
    #     else:
    #         latents = self.prev_step(noise_pred, t, latents)
    #     return latents

    @torch.no_grad()
    def latent2image(self,latents):
        latents = (1 / self.model.vae.config.scaling_factor) * latents
        images = self.model.vae.decode(latents).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        return images

    @torch.no_grad()
    def image2latent(self, image):
        latent = self.model.vae.encode(image * 2 - 1)
        latent = self.model.vae.config.scaling_factor * latent.latent_dist.sample()
        return latent

    @torch.no_grad()
    def init_prompt(self, prompt: str,
                    height: Optional[int] = None,
                    width: Optional[int] = None,
                    original_size: Optional[Tuple[int, int]] = None,
                    crops_coords_top_left: Tuple[int, int] = (0, 0),
                    target_size: Optional[Tuple[int, int]] = None,
                    ):
        height = height or self.model.default_sample_size * self.model.vae_scale_factor
        width = width or self.model.default_sample_size * self.model.vae_scale_factor
        original_size = original_size or (height, width)
        target_size = target_size or (height, width)
        text_encoder_projection_dim = self.model.text_encoder_2.config.projection_dim
        prompt_embeds,_,pooled_prompt_embeds,_=self.model.encode_prompt(prompt)
        add_time_ids = self.model._get_add_time_ids(
            original_size,
            crops_coords_top_left,
            target_size,
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )
        add_text_embeds = pooled_prompt_embeds
        # print(pooled_prompt_embeds.device)
        # print(prompt_embeds.device)
        add_text_embeds=add_text_embeds.to(self.model.device)
        add_time_ids=add_time_ids.to(self.model.device)
        # print(add_time_ids.device)
        self.context = prompt_embeds
        self.added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        # self.cross_attention_kwargs = self.model.cross_attention_kwargs
        self.prompt = prompt

    @torch.no_grad()
    def ddim_loop(self, latent):
        # uncond_tokens, cond_tokens = self.context_l.chunk(2)
        # uncond_pooled, cond_pooled = self.context_g.chunk(2)
        # print(cond_tokens.shape,cond_pooled.shape)
        # cond_emb = torch.concat([cond_tokens,cond_pooled], dim=0)
        all_latent = [latent]
        latent = latent.clone().detach()
        ddim_steps = self.steps
        for i in range(ddim_steps):
            t = self.model.scheduler.timesteps[len(self.model.scheduler.timesteps) - i - 1]
            noise_pred = self.get_noise_pred_single(latent, t, self.context)
            latent = self.next_step(noise_pred, t, latent)
            all_latent.append(latent)
        return all_latent

    @property
    def scheduler(self):
        return self.model.scheduler

    @torch.no_grad()
    def ddim_inversion(self, image):
        latent = self.image2latent(image)
        image_rec = self.latent2image(latent)
        ddim_latents = self.ddim_loop(latent)
        return image_rec, ddim_latents

    def extend_ddim_invert(self, image: str, prompt: str):
        self.init_prompt(prompt)
        image_gt = image
        # print("DDIM inversion...")
        image_rec, ddim_latents = self.ddim_inversion(image_gt)
        return ddim_latents[-1]

    def __init__(self, model,steps):
        self.model = model
        self.steps = steps
        self.tokenizer_l= self.model.tokenizer
        self.tokenizer_g = self.model.tokenizer_2
        self.model.scheduler.set_timesteps(steps)
        self.prompt = None
        self.context = None
        self.pooled = None
        self.added_cond_kwargs = None
