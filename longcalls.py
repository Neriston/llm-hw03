"""Length ablation with the same prompts and ranking as predict.py."""
from engine import predict
from predict import make_prompts
from task import parse, refine


if __name__ == "__main__":
    predict(make_prompts, lambda text: {"calls":parse(text)}, limit=320, refine=refine)
