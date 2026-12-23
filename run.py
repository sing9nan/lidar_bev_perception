import argparse
from workflow import train, evaluate
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "evaluate", "download"])

    parser.add_argument("--seed", type=int, default=498)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output/"))
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", type=str, default="output/checkpoint_best.pt")
    parser.add_argument("--augment", action="store_true")

    args = parser.parse_args()
    if(args.action == "download"):
        from data import download
        download()
    elif(args.action == "train"):
        train(args) 
    elif(args.action == "evaluate"):
        evaluate(args) 