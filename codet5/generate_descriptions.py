import time
import pandas as pd
import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration
from tqdm import tqdm

DATA_PATH = "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet"
OUTPUT_DIR = "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a"
MODEL_NAME = "Salesforce/codet5-base-codexglue-sum-python"
NUM_ROWS = 2000
BATCH_SIZE = 16
CODE_FIELD_CANDIDATES = ["code", "source_code", "snippet"]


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
    tokenizer = RobertaTokenizer.from_pretrained("Salesforce/codet5-base")
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return tokenizer, model, device


def generate_batch(batch_codes, tokenizer, model, device):
    prompts = []
    for code in batch_codes:
        if pd.isna(code) or str(code).strip() == "":
            prompts.append("Summarize the following code:\n")
        else:
            prompts.append(f"Summarize the following code:\n{code}")

    inputs = tokenizer(
        prompts,
        max_length=512,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=128,
            num_beams=4,
            num_return_sequences=2,
            early_stopping=True,
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    desc_1_list = []
    desc_2_list = []
    for i in range(len(batch_codes)):
        d1 = decoded[i * 2]
        d2 = decoded[i * 2 + 1]
        if pd.isna(batch_codes[i]) or str(batch_codes[i]).strip() == "":
            d1, d2 = "", ""
        desc_1_list.append(d1)
        desc_2_list.append(d2)

    return desc_1_list, desc_2_list


def main():
    start_time = time.time()

    print("Loading data...")
    codes = load_data()
    print(f"Loaded {len(codes)} code snippets.")

    print("Loading model...")
    tokenizer, model, device = load_model()
    print("Model loaded.")

    all_desc_1 = []
    all_desc_2 = []

    for i in tqdm(range(0, len(codes), BATCH_SIZE), desc="Generating"):
        batch = codes[i : i + BATCH_SIZE]
        d1, d2 = generate_batch(batch, tokenizer, model, device)
        all_desc_1.extend(d1)
        all_desc_2.extend(d2)

        if (i + BATCH_SIZE) % 200 < BATCH_SIZE:
            print(f"  Processed {min(i + BATCH_SIZE, len(codes))}/{len(codes)}")

    df = pd.DataFrame(
        {
            "index": list(range(len(codes))),
            "code": codes,
            "desc_1": all_desc_1,
            "desc_2": all_desc_2,
        }
    )
    df["input_1"] = df["desc_1"] + "\n" + df["code"].fillna("")
    df["input_2"] = df["desc_2"] + "\n" + df["code"].fillna("")

    full_path = f"{OUTPUT_DIR}/codet5_generated_descriptions.parquet"
    g1_path = f"{OUTPUT_DIR}/input_group_1.parquet"
    g2_path = f"{OUTPUT_DIR}/input_group_2.parquet"

    df.to_parquet(full_path, index=False)
    df[["index", "code", "desc_1", "input_1"]].to_parquet(g1_path, index=False)
    df[["index", "code", "desc_2", "input_2"]].to_parquet(g2_path, index=False)

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Saved:\n  {full_path}\n  {g1_path}\n  {g2_path}")


if __name__ == "__main__":
    main()
