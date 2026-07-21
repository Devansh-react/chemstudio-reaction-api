from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "google/flan-t5-base"
ADAPTER = "Davyjpr160/flan-t5-mech-uspto-31k-reaction-predictor"


def download_models():

    print("Downloading tokenizer...")
    AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Downloading base model...")
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    print("Downloading LoRA adapter...")
    PeftModel.from_pretrained(base, ADAPTER)

    print("Models cached successfully.")