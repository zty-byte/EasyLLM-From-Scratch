"""Train a tiny character-level Decoder-only Transformer on CPU (no downloads required)."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import Config, LanguageModel


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    text = "A fox found a key. The key opened a little red door.\n"
    alphabet = sorted(set(text))
    ids = torch.tensor([alphabet.index(c) for c in text], dtype=torch.long)
    context = 24
    blocks = ids.unfold(0, context + 1, 1)

    cfg = Config(
        width=48,
        layers=2,
        heads=3,
        hidden=128,
        vocab=len(alphabet),
        length=context,
        theta=10000.0,
        tie=True,
        init=0.02,
    )
    model = LanguageModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)

    for step in range(1, 121):
        batch = blocks[torch.randint(len(blocks), (8,))]
        x, y = batch[:, :-1], batch[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 40 == 0:
            print(f"step {step:3d}  train loss {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        prompt = "A fox"
        prefix = ids[: len(prompt)].tolist()
        for _ in range(len(text) - len(prompt)):
            logits = model(torch.tensor([prefix[-context:]], dtype=torch.long))
            prefix.append(int(logits[0, -1].argmax().item()))
        print("".join(alphabet[i] for i in prefix))


if __name__ == "__main__":
    main()
