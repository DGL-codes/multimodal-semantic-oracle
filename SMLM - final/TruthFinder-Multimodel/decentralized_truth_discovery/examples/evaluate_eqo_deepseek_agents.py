"""Evaluate EqO-RepW with DeepSeek agent tool calls."""

from .evaluate_deepseek_baseline import main as evaluate


def main(argv=None):
    return evaluate("EqO-RepW", argv)


if __name__ == "__main__":
    main()
