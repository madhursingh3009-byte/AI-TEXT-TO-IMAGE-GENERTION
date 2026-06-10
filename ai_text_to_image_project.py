# -*- coding: utf-8 -*-

import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)

pipe = pipe.to(device)
pipe.enable_attention_slicing()

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

def generate_image(prompt):
    image = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    return image

interface = gr.Interface(
    fn=generate_image,
    inputs=gr.Textbox(
        label="Enter Prompt",
        placeholder="A futuristic city at sunset"
    ),
    outputs=gr.Image(label="Generated Image"),
    title="AI Text-to-Image Generator",
    description="Generate images using Stable Diffusion"
)

if __name__ == "__main__":
    interface.launch()