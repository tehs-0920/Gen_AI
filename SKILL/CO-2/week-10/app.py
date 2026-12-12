
import time
import torch

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


# ==================================================
# EXPERIMENT 10
# BERT vs GPT-2 vs FLAN-T5
# ==================================================

app = FastAPI(
    title="Experiment 10 - Transformer Model Comparison"
)


# ==================================================
# LOAD THREE TRANSFORMER MODELS
# ==================================================

print("\nLoading models...")

print("Loading BERT Encoder...")

bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

print("Loading GPT-2 Decoder...")

gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("Loading Flan-T5 Encoder-Decoder...")

flan_tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

flan_model.eval()

print("\nAll three models loaded successfully!")


# ==================================================
# FIVE-QUESTION TEST DATASET
# ==================================================

GOLDEN = [

    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },

    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },

    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },

    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },

    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }

]


# ==================================================
# EXECUTION TIME CALCULATION
# ==================================================

def timed(function, *args):

    start = time.time()

    result = function(*args)

    duration = round(
        (time.time() - start) * 1000
    )

    return result, duration


# ==================================================
# BERT - FILL MASK PREDICTION
# ==================================================

def run_bert(sentence):

    results = bert(
        sentence,
        top_k=3
    )

    return [

        {
            "token": item["token_str"].strip(),
            "p": round(item["score"], 4)
        }

        for item in results

    ]


# ==================================================
# GPT-2 - TEXT GENERATION
# ==================================================

def run_gpt2(prompt, max_new_tokens=25):

    result = gpt2(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return result[len(prompt):].strip()


# ==================================================
# FLAN-T5 - TEXT GENERATION
# ==================================================

def run_flan(prompt, max_new_tokens=40):

    inputs = flan_tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        output = flan_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens
        )

    return flan_tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


# ==================================================
# INPUT REQUEST MODEL
# ==================================================

class CompareIn(BaseModel):

    bert_text: str

    text: str

    context: str | None = None


# ==================================================
# HOME PAGE
# ==================================================

@app.get("/")
def home():

    return FileResponse(
        "static/index.html"
    )


# ==================================================
# COMPARE BERT, GPT-2 AND FLAN-T5
# ==================================================

@app.post("/compare")
def compare(body: CompareIn):

    context = (body.context or "").strip()

    text = body.text.strip()

    bert_input = f"{context} {body.bert_text}".strip()

    if text.endswith("?"):

        gpt_input = (
            f"{context} Question: {text}\nAnswer:"
        ).strip()

        flan_input = (
            f"Context: {context}\nQuestion: {text}"
            if context else text
        )

    else:

        gpt_input = f"{context} {text}".strip()

        flan_input = (
            f"Context: {context}\n{text}"
            if context else text
        )

    result = {

        "inputs": {

            "bert": bert_input,

            "gpt2": gpt_input,

            "flan": flan_input

        }

    }

    # BERT prediction

    if "[MASK]" in bert_input:

        result["bert"], result["bert_ms"] = timed(
            run_bert,
            bert_input
        )

    else:

        result["bert"] = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]

        result["bert_ms"] = 0

    # GPT-2 generation

    result["gpt2"], result["gpt2_ms"] = timed(
        run_gpt2,
        gpt_input
    )

    # Flan-T5 generation

    result["flan"], result["flan_ms"] = timed(
        run_flan,
        flan_input
    )

    return result


# ==================================================
# FIVE-QUESTION AUTOMATED EVALUATION
# ==================================================

@app.get("/golden")
def golden():

    rows = []

    scores = {

        "bert": 0,

        "gpt2": 0,

        "flan": 0

    }

    for item in GOLDEN:

        expected = item["expected"]

        # BERT

        bert_answer = run_bert(
            item["cloze"]
        )[0]["token"]

        # GPT-2

        gpt_result = run_gpt2(
            item["stem"],
            12
        )

        gpt_answer = (

            gpt_result.split()[0].strip(".,")

            if gpt_result else ""

        )

        # Flan-T5

        flan_result = run_flan(

            "Answer the question in one word: "
            + item["question"],

            10

        )

        flan_answer = (

            flan_result.split()[0].strip(".,")

            if flan_result else ""

        )

        # Evaluate answers

        hits = {

            "bert": bert_answer.lower().startswith(expected),

            "gpt2": gpt_answer.lower().startswith(expected),

            "flan": flan_answer.lower().startswith(expected)

        }

        for model in scores:

            if hits[model]:

                scores[model] += 1

        rows.append({

            "question": item["question"],

            "expected": expected,

            "bert": bert_answer,

            "gpt2": gpt_answer,

            "flan": flan_answer,

            "hits": hits

        })

    return {

        "rows": rows,

        "score": scores,

        "total": len(GOLDEN)

    }


# ==================================================
# START FASTAPI SERVER
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000

    )
