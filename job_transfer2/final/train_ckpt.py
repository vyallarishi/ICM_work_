"""train_lora.py unchanged (same recipe), plus a restart file every CKPT_EVERY updates. If the job is cut off, running the
same command again continues from the last complete restart file. Restart files are removed once the trained model is saved.
The library classes are changed in place (not replaced by name), so the order in which modules load does not matter.
STOP_AT=<update> is for the short test only: a run that starts from the beginning stops there."""
import glob
import os
import shutil
import sys

RANK0 = os.environ.get("RANK", "0") == "0"


def complete(d):
    n = int(os.environ.get("WORLD_SIZE", "1"))
    rng = glob.glob(d + "/rng_state*.pth")
    return all(os.path.isfile(f"{d}/{f}") for f in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
                                                    "trainer_state.json")) and len(rng) == n


def last(out):
    c = [d for d in glob.glob(out + "/checkpoint-*") if complete(d)]
    return max(c, key=lambda d: int(d.rsplit("-", 1)[1])) if c else None


def switch_on(out):
    import transformers.integrations.tensor_parallel as tp
    from transformers.trainer import Trainer
    from transformers.training_args import TrainingArguments
    # peft 0.19.1 imports this name when it loads a restart file, transformers 4.57.6 does not have it. It only matters for
    # models split across GPUs, which is not done here.
    if not hasattr(tp, "EmbeddingParallel"):
        tp.EmbeddingParallel = type("EmbeddingParallel", (), {})
    init, train, step = TrainingArguments.__init__, Trainer.train, Trainer.training_step
    every, stop = int(os.environ.get("CKPT_EVERY", "1000")), int(os.environ.get("STOP_AT", "0"))

    def new_init(self, *a, **k):
        k.update(save_strategy="steps", save_steps=every, save_total_limit=2)
        init(self, *a, **k)

    def new_train(self, *a, **k):
        if self.args.save_steps != every or getattr(self.args.save_strategy, "value", self.args.save_strategy) != "steps":
            raise SystemExit("restart files are not switched on")
        c = last(out)
        if RANK0:
            print(f"continuing from {c}" if c else "starting from the beginning", flush=True)
        if stop and not c:
            def new_step(s, *x, **y):
                if s.state.global_step >= stop:
                    raise SystemExit("stopped on purpose (test)")
                return step(s, *x, **y)
            Trainer.training_step = new_step
        return train(self, resume_from_checkpoint=c)

    TrainingArguments.__init__, Trainer.train = new_init, new_train


def main():
    out = sys.argv[sys.argv.index("--out") + 1]
    switch_on(out)
    from icm.experiments.q09_does_the_dataset_beat_translation import train_lora
    train_lora.main()
    if RANK0 and os.path.isfile(out + "/q09_train_args.json"):
        for d in glob.glob(out + "/checkpoint-*"):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
