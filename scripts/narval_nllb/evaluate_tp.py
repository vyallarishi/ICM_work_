"""evaluate_save.py unchanged, with the model split over TP GPUs (one 40 GB A100 is too small for a fast run)."""
import os


def main():
    import vllm, evaluate_save
    init = vllm.LLM.__init__

    def patched(self, *a, **k):
        k.setdefault("tensor_parallel_size", int(os.environ["TP"])); init(self, *a, **k)

    vllm.LLM.__init__ = patched
    evaluate_save.main()


if __name__ == "__main__":
    main()
