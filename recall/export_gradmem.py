"""Delayed recall in the format of the official GradMem runner (https://github.com/yurakuratov/gradmem). Optional.

    python -m recall.export_gradmem --loads 4 8 --out workspace/records/recall/gradmem

Writes a dataset with the columns context, query and target, as run_gradmemgpt_on_kv_retrieval.py loads it: the uncued training
documents of these loads, one question each, and the validation documents with their target question. Run it in the environment
of that repository, because it needs the `datasets` package. Then, in its folder, with J gradient steps per write (J = 1 or 5):

    accelerate launch --config_file accelerate.yaml --mixed_precision no run_gradmemgpt_on_kv_retrieval.py \\
        --exp_path runs/recall_m1_J5 --data_path <the folder written here> --pretrained_model gpt2 --per_device_batch_size 64 \\
        --n_mem_tokens 1 --K 5 --last_K_second_order 5 --grad_mode second --use_adam false --inner_lr 0.25 \\
        --use_mem_proj --mem_proj_mode proj --use_write_head --learning_rate 1e-4 --max_steps 50000 --eval_steps 500 --seed 17

Its K counts gradient steps, not latent slots. The inner settings are those of its GPT-2 script for SQuAD and are not tuned here.
Its scores belong in a separate table: the write uses gradients of a reconstruction loss, so it costs far more computation.
"""

import argparse

from backbone import load_tokenizer
from config import find_model
from recall.data import load_pools, load_rows, static_episode


def as_text(tok, episode):
    """One example as text. The runner tokenizes it again, so the tokens have to survive the way through text."""
    query = episode.queries[0]
    context, asked, target = tok.decode(episode.document), tok.decode(query.tokens), tok.decode(query.answer)
    assert tok(context)["input_ids"] == episode.document and tok(asked + target)["input_ids"] == query.tokens + query.answer, episode.episode_id
    return {"context": context, "query": asked, "target": target}


def examples(tok, pools, split, loads):
    rows = [r for r in load_rows("static", split) if r["load"] in loads and not r.get("cued") and not r.get("filler")]
    return [as_text(tok, static_episode(pools, r)) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loads", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from datasets import Dataset, DatasetDict

    tok, pools = load_tokenizer(find_model("gpt2")), load_pools()
    parts = {name: examples(tok, pools, split, args.loads) for name, split in (("train", "train"), ("valid", "val"))}
    DatasetDict({name: Dataset.from_list(rows) for name, rows in parts.items()}).save_to_disk(args.out)
    print({name: len(rows) for name, rows in parts.items()}, parts["valid"][0])


if __name__ == "__main__":
    main()
