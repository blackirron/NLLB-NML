from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel
import torch

app = FastAPI()

print("Loading model...")
base_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
model = PeftModel.from_pretrained(base_model, "Mayank2305/nllb-en-hi-mixed-v1")
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")

device = "cpu"
model = model.to(device)
model.eval()
print("Model loaded!")


class TranslateRequest(BaseModel):
    text: str
    max_length: int = 80
    num_beams: int = 4


@app.get("/")
def root():
    return {"status": "ok", "model": "nllb-en-hi-lora"}


@app.post("/translate")
def translate(request: TranslateRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if len(request.text.split()) > 100:
        raise HTTPException(status_code=400, detail="Max 100 words")

    try:
        tokenizer.src_lang = "eng_Latn"
        inputs = tokenizer(
            request.text, return_tensors="pt", truncation=True, max_length=80
        ).to(device)

        tgt_id = tokenizer.convert_tokens_to_ids("hin_Deva")

        with torch.no_grad():
            out = model.generate(
                **inputs,
                forced_bos_token_id=tgt_id,
                max_length=request.max_length,
                num_beams=request.num_beams,
                early_stopping=True
            )

        translated = tokenizer.decode(out[0], skip_special_tokens=True)
        return {"translated": translated, "source": request.text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/translate/batch")
def translate_batch(texts: list[str]):
    if len(texts) > 10:
        raise HTTPException(status_code=400, detail="Max 10 texts per batch")

    tokenizer.src_lang = "eng_Latn"
    tgt_id = tokenizer.convert_tokens_to_ids("hin_Deva")

    inputs = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=80
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            forced_bos_token_id=tgt_id,
            max_length=80,
            num_beams=4,
            early_stopping=True
        )

    results = tokenizer.batch_decode(out, skip_special_tokens=True)
    return {"translations": results, "sources": texts}
