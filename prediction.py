import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

MODEL_ID = "Davyjpr160/flan-t5-mech-uspto-31k-reaction-predictor"
BASE_MODEL = "google/flan-t5-base"


class ReactionPredictor:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        print("Loading base model...")
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )

        print("Loading LoRA adapter...")
        self.model = PeftModel.from_pretrained(
            base_model,
            MODEL_ID,
        )

        self.model.to(self.device)
        self.model.eval()

        print("Model Loaded Successfully!")

    @torch.inference_mode()
    def predict(self, reactants: str, mechanism: str):

        prompt = f"{mechanism}: {reactants}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            num_beams=10,
            max_new_tokens=128,
        )

        prediction = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        return prediction