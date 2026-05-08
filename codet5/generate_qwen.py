import time
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

DATA_PATH = "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet"
OUTPUT_DIR = "/home/sliufo/nlp/classification/data/qwen_t0"
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
NUM_ROWS = 20000
BATCH_SIZE = 16
CODE_FIELD_CANDIDATES = ["code", "source_code", "snippet"]

SYSTEM_PROMPT = "You are a helpful assistant that summarizes code. Given a code snippet, output a short one-sentence task description of what the code does. Output ONLY the description, nothing else."


def load_data():
    df = pd.read_parquet(DATA_PATH).head(NUM_ROWS).reset_index(drop=True)
    code_field = None
    for name in CODE_FIELD_CANDIDATES:
        if name in df.columns:
            code_field = name
            break
    if code_field is None:
        print(f"Error: no code column found. Available columns: {df.columns.tolist()}")
        raise SystemExit(1)
    codes = df[code_field].tolist()
    return codes


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16
    ).to(device)
    model.eval()
    return tokenizer, model, device


def build_prompt(tokenizer, code):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following code:\n{code}"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(batch_codes, tokenizer, model, device):
    prompts = []
    empty_mask = []
    for code in batch_codes:
        if pd.isna(code) or str(code).strip() == "":
            prompts.append(build_prompt(tokenizer, "# empty"))
            empty_mask.append(True)
        else:
            prompts.append(build_prompt(tokenizer, str(code)))
            empty_mask.append(False)

    inputs = tokenizer(
        prompts,
        max_length=1024,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(device)

    prompt_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        out = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=128,
            do_sample=False,
        )
        dec = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)

    descs = []
    for i in range(len(batch_codes)):
        d = dec[i].strip()
        if empty_mask[i]:
            d = ""
        descs.append(d)

    return descs


def main():
    start_time = time.time()

    print("Loading data...")
    codes = load_data()
    print(f"Loaded {len(codes)} code snippets.")

    print("Loading model...")
    tokenizer, model, device = load_model()
    print("Model loaded.")

    all_descs = []

    for i in tqdm(range(0, len(codes), BATCH_SIZE), desc="Generating"):
        batch = codes[i : i + BATCH_SIZE]
        descs = generate_batch(batch, tokenizer, model, device)
        all_descs.extend(descs)

        if (i + BATCH_SIZE) % 200 < BATCH_SIZE:
            print(f"  Processed {min(i + BATCH_SIZE, len(codes))}/{len(codes)}")

    df = pd.DataFrame(
        {
            "index": list(range(len(codes))),
            "code": codes,
            "desc": all_descs,
        }
    )
    df["input"] = df["desc"] + "\n" + df["code"].fillna("")

    full_path = f"{OUTPUT_DIR}/test_set_qwen_generated_descriptions.parquet"

    df.to_parquet(full_path, index=False)

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Saved: {full_path}")


if __name__ == "__main__":
    main()
