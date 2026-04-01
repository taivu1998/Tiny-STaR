from unsloth import FastLanguageModel
from typing import Tuple, Any

def load_model(config: dict) -> Tuple[Any, Any]:
    """
    Loads Unsloth model for LoRA training.
    """
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config['model']['base_model'],
        max_seq_length=config['model']['max_seq_length'],
        dtype=None, 
        load_in_4bit=config['model']['load_in_4bit'],
    )
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=config['training']['lora_r'],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=config['training']['lora_alpha'],
        lora_dropout=config['training']['lora_dropout'],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config['project']['seed'],
    )
    
    return model, tokenizer