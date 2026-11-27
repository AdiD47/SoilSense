from __future__ import annotations

import os
from typing import Any

import torch
from PIL import Image
from rich.console import Console
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

console = Console()


class SoilExpertLLM:
    """
    Integrates the 'Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled' model
    to provide expert engineering analysis of the XGBoost soil strength predictions.
    """

    def __init__(self, model_id: str = "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled"):
        self.model_id = model_id
        self.is_loaded = False
        self.tokenizer: Any = None
        self.model: Any = None

    def load_model(self) -> None:
        """Loads the LLM into memory. Note: A 27B model requires roughly 16-24GB VRAM in 4-bit quantization."""
        if self.is_loaded:
            return

        with console.status(f"[bold yellow]Loading LLM Weights for {self.model_id}... (this might take a while)[/bold yellow]", spinner="aesthetic"):
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
                self.is_loaded = True
                console.print(f"[green]OK[/green] Successfully loaded {self.model_id} into GPU memory!")
            except Exception as e:  # noqa: BLE001
                console.print(f"[bold red]Failed to load LLM: {e!s}[/bold red]")
                console.print("[dim]Hint: Ensure you have huggingface_hub, transformers, bitsandbytes, and accelerate installed.[/dim]")

    def generate_expert_report(self, mixture_data: dict[str, float], predicted_ucs: float, visual_analysis: str | None = None) -> str:
        """Generates a civil engineering analysis based on the soil mixture and predicted strength."""
        if not self.is_loaded or self.tokenizer is None or self.model is None:  # type: ignore[union-attr]
            console.print("[yellow]Warning: Model not loaded. Skipping LLM analysis.[/yellow]")
            return "Analysis skipped."

        visual_context = ""
        if visual_analysis:
            visual_context = f"\n**Visual Sample Analysis (from InternVL3):**\n{visual_analysis}\n"

        prompt = (
            f"You are a Geotechnical Engineering AI. Analyze the following stabilized soil mixture "
            f"and its predicted Unconfined Compressive Strength (UCS).\n\n"
            f"**Mixture Composition:**\n"
            f"- Rice Husk Ash (RH): {mixture_data.get('RH_Percent', 0)}%\n"
            f"- Ground Granulated Blast-Furnace Slag (GGBFS): {mixture_data.get('GGBFS_Percent', 0)}%\n"
            f"- Curing Time: {mixture_data.get('Curing_Days', 0)} days\n"
            f"- Differential Free Swell Index (DFSI): {mixture_data.get('DFSI_Percent', 0)}%\n\n"
            f"**XGBoost AI Predicted Target (UCS):** {predicted_ucs:.2f} kPa\n"
            f"{visual_context}\n"
            f"Provide a brief, single-paragraph professional assessment of this mixture's viability "
            f"for road subgrade construction. Discuss the curing time, strength suitability, and visually observed texture."
        )

        messages = [
            {"role": "system", "content": "You are a highly competent, distilled geotechnical reasoning assistant."},
            {"role": "user", "content": prompt},
        ]

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")

        with console.status("[bold magenta]Generating Geotechnical Assessment via 27B Distilled LLM...[/bold magenta]", spinner="point"):
            generated_ids = self.model.generate(
                model_inputs.input_ids,
                max_new_tokens=256,
                temperature=0.3,
                repetition_penalty=1.1,
                do_sample=True,
            )
            # Filter out the prompt from the response
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return response.strip()


class SoilVisualVLM:
    """
    Integrates the massive 'OpenGVLab/InternVL3-78B' Vision-Language Model
    to visually analyze the soil sample mixture prior to numerical assessment.
    """

    def __init__(self, model_id: str = "OpenGVLab/InternVL3-78B"):
        self.model_id = model_id
        self.is_loaded = False
        self.tokenizer: Any = None
        self.model: Any = None

    def load_model(self) -> None:
        """Loads InternVL3-78B. Note: A 78B VLM requires massive VRAM (~48GB+ even in 4-bit)"""
        if self.is_loaded:
            return

        with console.status(f"[bold cyan]Loading massive Vision VLM {self.model_id}...[/bold cyan]", spinner="bouncingBar"):
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
                self.model = AutoModel.from_pretrained(
                    self.model_id,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
                if hasattr(self.model, "eval"):
                    self.model.eval()
                self.is_loaded = True
                console.print(f"[green]OK[/green] Successfully loaded Vision VLM {self.model_id}!")
            except Exception as e:  # noqa: BLE001
                console.print(f"[bold red]Failed to load Vision VLM: {e!s}[/bold red]")
                console.print("[dim]Hint: 78B models require 40GB+ VRAM. Ensure you have the hardware.[/dim]")

    def analyze_sample_image(self, image_path: str) -> str:
        """Analyzes an image of the soil mixture."""
        if not self.is_loaded or self.tokenizer is None or self.model is None:  # type: ignore[union-attr]
            console.print("[yellow]Warning: Vision VLM not loaded. Skipping visual analysis.[/yellow]")
            return "Visual analysis skipped."

        if not os.path.exists(image_path):
            console.print(f"[yellow]Warning: Image {image_path} not found. Skipping visual analysis.[/yellow]")
            return "No image provided."

        with console.status("[bold cyan]Analyzing soil texture visually via 78B VLM...[/bold cyan]", spinner="point"):
            try:
                pixel_values = self._load_image(image_path).to(torch.float16).cuda()

                generation_config = {"max_new_tokens": 512, "do_sample": False}
                question = "<image>\nPlease describe the geotechnical visual properties, texture, and moisture appearance of this stabilized soil sample."

                response = self.model.chat(self.tokenizer, pixel_values, question, generation_config)
                return str(response).strip()
            except Exception as e:  # noqa: BLE001
                return f"Visual Analysis Failed: {e!s}"

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Helper to transform image for InternVL3."""
        import torchvision.transforms as T  # type: ignore[import-untyped]
        transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((448, 448)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        image = Image.open(image_path)
        tensor: torch.Tensor = transform(image)  # type: ignore[assignment]
        return tensor.unsqueeze(0)
