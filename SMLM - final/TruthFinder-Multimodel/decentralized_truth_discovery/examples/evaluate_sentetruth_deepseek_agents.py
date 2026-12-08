"""Evaluate SenteTruth with DeepSeek agent tool calls."""

from .evaluate_deepseek_baseline import main as evaluate


def main(argv=None):
    return evaluate("SenteTruth", argv)


if __name__ == "__main__":
    main()
