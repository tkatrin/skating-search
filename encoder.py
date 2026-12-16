import os

import numpy as np

from corpus import SEED

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.manual_seed(SEED)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        path = os.environ.get("SKATE_MODEL", MODEL)
        options = {} if path != MODEL else {"revision": REV}
        self.tok = AutoTokenizer.from_pretrained(path, **options)
        self.model = AutoModel.from_pretrained(
            path, **options, attn_implementation="eager"
        ).eval()

    def encode(self, texts):
        import torch

        blocks = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                inputs = self.tok(
                    texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                mask = inputs["attention_mask"].unsqueeze(-1)
                h = self.model(**inputs).last_hidden_state
                z = (h * mask).sum(1) / mask.sum(1)
                blocks.append(torch.nn.functional.normalize(z, dim=1).numpy())
                if (i + 32) % 640 == 0:
                    print("Encoded", i + 32, flush=True)
        return np.vstack(blocks)
