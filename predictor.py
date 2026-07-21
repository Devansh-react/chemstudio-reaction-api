import torch

from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_ID = "Davyjpr160/flan-t5-mech-uspto-31k-reaction-predictor"
BASE_MODEL = "google/flan-t5-base"


class ReactionPredictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        print("Loading base model...")

        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        )

        print("Loading LoRA adapter...")

        model = PeftModel.from_pretrained(
            base_model,
            MODEL_ID,
        )

        print("Merging LoRA...")

        self.model = model.merge_and_unload()

        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded on {self.device}")

    @torch.inference_mode()
    def predict(
        self,
        reactants: str,
        mechanism: str,
    ) -> str:

        prompt = f"{mechanism}: {reactants}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model.generate(
            **inputs,
            num_beams=10,
            max_new_tokens=128,
        )

        return self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )
        
        
        


