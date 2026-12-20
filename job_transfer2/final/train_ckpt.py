"""train_lora.py unchanged (same recipe), plus a restart file every CKPT_EVERY updates. If the job is cut off, running the
same command again continues from the last complete restart file. Restart files are removed once the trained model is saved."""
import glob
import os
import shutil
import sys


def complete(d):
    n = int(os.environ.get("WORLD_SIZE", "1"))
    rng = glob.glob(d + "/rng_state*.pth")
    return all(os.path.isfile(f"{d}/{f}") for f in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
                                                    "trainer_state.json")) and len(rng) == n


def last(out):
    c = [d for d in glob.glob(out + "/checkpoint-*") if complete(d)]
    return max(c, key=lambda d: int(d.rsplit("-", 1)[1])) if c else None


def main():
    import transformers as T
    from icm.experiments.q09_does_the_dataset_beat_translation import train_lora
    # peft 0.19.1 imports this name when it loads a restart file, transformers 4.57.6 does not have it. It only matters for
    # models split across GPUs, which is not done here.
    import transformers.integrations.tensor_parallel as tp
    if not hasattr(tp, "EmbeddingParallel"):
        tp.EmbeddingParallel = type("EmbeddingParallel", (), {})
    out = sys.argv[sys.argv.index("--out") + 1]
    Args, Base = T.TrainingArguments, T.Trainer

    def args(**k):
        k.update(save_strategy="steps", save_steps=int(os.environ.get("CKPT_EVERY", "1000")), save_total_limit=2)
        return Args(**k)

    class Trainer(Base):
        def train(self, *a, **k):
            c = last(out)
            if os.environ.get("RANK", "0") == "0":
                print("continuing from " + c if c else "starting from the beginning", flush=True)
            return super().train(resume_from_checkpoint=c)

    T.TrainingArguments, T.Trainer = args, Trainer
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer as t, TrainingArguments as g, set_seed  # noqa: F401
    if t is not Trainer or g is not args:
        raise SystemExit("restart files are not switched on")
    train_lora.main()
    if os.environ.get("RANK", "0") == "0" and os.path.isfile(out + "/q09_train_args.json"):
        for d in glob.glob(out + "/checkpoint-*"):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
