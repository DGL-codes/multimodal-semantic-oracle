import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MODELS = [
    ("--clip-model", "openai/clip-vit-base-patch32", "clip-vit-base-patch32"),
    ("--chart-model", "PaddlePaddle/PP-Chart2Table_safetensors", "PP-Chart2Table_safetensors"),
    ("--languagebind-model", "LanguageBind/LanguageBind_Image", "LanguageBind_Image"),
    ("--ebind-model", "encord-team/ebind-audio-vision", "ebind-audio-vision"),
    ("--qwen-model", "Qwen/Qwen2.5-Omni-3B", "Qwen2.5-Omni-3B"),
]
METHOD_MODELS = {
    "ours": {"--clip-model", "--chart-model"},
    "languagebind": {"--languagebind-model"},
    "ebind": {"--ebind-model"},
    "qwen": {"--qwen-model"},
}


def complete(folder, flag=None):
    if not (folder / "config.json").is_file():
        return False
    if flag == "--ebind-model":
        backbone = folder / "backbones/PE-Core-L14-336/PE-Core-L14-336.pt"
        projector = folder / "model.safetensors"
        return all(path.is_file() and path.stat().st_size > 0 for path in (backbone, projector))
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = folder / name
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text())["weight_map"].values())
                return bool(shards) and all((folder / shard).is_file() and (folder / shard).stat().st_size > 0 for shard in shards)
            except (ValueError, KeyError, OSError):
                return False
    return any((folder / name).is_file() and (folder / name).stat().st_size > 0
               for name in ("model.safetensors", "pytorch_model.bin"))


def discover(roots, models=MODELS):
    found = {flag: [] for flag, _, _ in models}
    skip = {".git", ".venv", "venv", "envs", "node_modules", "__pycache__", "site-packages"}
    for root in roots:
        if not root.is_dir():
            continue
        print(f"Searching {root}", flush=True)
        for directory, children, files in os.walk(root):
            children[:] = [child for child in children if child not in skip]
            if "config.json" not in files:
                continue
            folder = Path(directory)
            normalized = str(folder).lower().replace("_", "-")
            for flag, _, name in models:
                if name.lower().replace("_", "-") in normalized and complete(folder, flag):
                    found[flag].append(folder)
        if all(found.values()):
            break
    return found


def main(argv=None):
    project = Path(__file__).resolve().parents[1]
    if not (project / "decentralized_truth_discovery/examples/compare_image_robustness.py").is_file():
        raise SystemExit(f"Evaluation script not found in {project}")
    parser = argparse.ArgumentParser(description="Launch image selectors with generation-ground-truth evaluation.")
    parser.add_argument("--data-dir", type=Path,
                        default=project / "decentralized_truth_discovery/data_agent-50_WeatherPicture-300")
    parser.add_argument("--reference-input", type=Path, help="Original chart manifest. Defaults to the dataset's reference manifest.")
    parser.add_argument("--output-dir", type=Path,
                        default=project / "decentralized_truth_discovery/examples/outputs/image_robustness_ground_truth")
    parser.add_argument("--log-file", type=Path, default=project / "image_robustness.log")
    parser.add_argument("--ratios", type=int, nargs="+", default=[0, 10, 20, 30, 40, 50])
    parser.add_argument("--attack-types", nargs="+", choices=("num", "trend"), default=["num", "trend"])
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHOD_MODELS), default=list(METHOD_MODELS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--foreground", action="store_true", help="Run synchronously, including on Windows")
    parser.add_argument("--check-only", action="store_true", help="Validate datasets synchronously without loading models")
    parser.add_argument("--plot-only", action="store_true", help="Export completed results synchronously without loading models")
    parser.add_argument("--include-saved-results", action="store_true")
    parser.add_argument("--comparison-dir", type=Path, action="append", default=[])
    parser.add_argument("--reparse-gemma", action="store_true",
                        help="Synchronously reparse saved Gemma replies and update scores without loading models")
    parser.add_argument("--refresh", action="store_true")
    for flag, _, _ in MODELS:
        parser.add_argument(flag, type=Path, help="Explicit local model directory")
    args = parser.parse_args(argv)
    if any(ratio < 0 or ratio > 100 for ratio in args.ratios):
        parser.error("--ratios must contain percentages between 0 and 100")
    if args.limit_batches is not None and args.limit_batches <= 0:
        parser.error("--limit-batches must be positive")
    if args.reparse_gemma and (args.refresh or args.check_only or args.plot_only or args.include_saved_results):
        parser.error("--reparse-gemma must be used separately from refresh, checks, plots and saved comparisons")
    if args.comparison_dir and not args.include_saved_results:
        parser.error("--comparison-dir requires --include-saved-results")
    data_dir, output_dir, log = args.data_dir.resolve(), args.output_dir.resolve(), args.log_file.resolve()
    if not (data_dir / "pic_demo.json").is_file():
        raise SystemExit(f"Clean dataset not found: {data_dir / 'pic_demo.json'}")
    experiment_args = ["--data-dir", str(data_dir), "--output-dir", str(output_dir)]
    if args.reference_input is not None:
        experiment_args.extend(["--reference-input", str(args.reference_input.resolve())])
    experiment_args.extend(["--ratios"] + [str(ratio) for ratio in args.ratios])
    experiment_args.extend(["--methods", *args.methods, "--device", args.device])
    experiment_args.extend(["--attack-types", *args.attack_types])
    if args.limit_batches is not None:
        experiment_args.extend(["--limit-batches", str(args.limit_batches)])
    if args.refresh:
        experiment_args.append("--refresh")
    if args.include_saved_results:
        experiment_args.append("--include-saved-results")
    for directory in args.comparison_dir:
        experiment_args.extend(["--comparison-dir", str(directory.resolve())])
    module_command = [sys.executable, "-u", "-m", "decentralized_truth_discovery.examples.compare_image_robustness"]
    if args.check_only or args.reparse_gemma or args.plot_only:
        operation = "--reparse-gemma" if args.reparse_gemma else ("--plot-only" if args.plot_only else "--check-only")
        explicit_arguments = []
        for flag, _, _ in MODELS:
            folder = getattr(args, flag[2:].replace("-", "_"))
            if folder is not None:
                explicit_arguments.extend([flag, str(folder.resolve())])
        subprocess.run(module_command + experiment_args + explicit_arguments + [operation], cwd=project, check=True)
        return
    required_flags = set().union(*(METHOD_MODELS[method] for method in args.methods))
    required_models = [model for model in MODELS if model[0] in required_flags]
    explicit = {flag: getattr(args, flag[2:].replace("-", "_")) for flag, _, _ in required_models}
    for flag, folder in explicit.items():
        if folder is not None and not complete(folder, flag):
            raise SystemExit(f"{flag}: incomplete model directory: {folder.resolve()}")
    found = {flag: [] for flag, _, _ in required_models}
    if not all(explicit.values()):
        found = discover([project.parent / "image-models", project.parent / "cache",
                          Path.home(), Path("/data"), Path("/mnt")], required_models)
    selected = {}
    environment = os.environ.copy()
    environment.pop("HF_HUB_OFFLINE", None)
    environment.pop("TRANSFORMERS_OFFLINE", None)
    environment.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
    for flag, repository, name in required_models:
        if explicit[flag] is not None:
            folder = explicit[flag].resolve()
        elif found[flag]:
            folder = max(found[flag], key=lambda path: ((path / "config.json").stat().st_mtime_ns, str(path)))
        else:
            folder = project.parent / "image-models" / name
            print(f"No complete weights found for {repository}. Downloading to {folder}", flush=True)
            if flag == "--ebind-model":
                subprocess.run([sys.executable, "-u", str(project / "scripts/download_ebind_model.py"),
                                "--destination", str(folder)], env=environment, check=True)
            else:
                subprocess.run([
                    sys.executable, "-c",
                    "import sys\nfrom tqdm.auto import tqdm\nfrom huggingface_hub import snapshot_download\n"
                    "class ETAProgress(tqdm):\n"
                    "    def __init__(self, *args, **kwargs):\n"
                    "        kwargs.update(disable=False, bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')\n"
                    "        super().__init__(*args, **kwargs)\n"
                    "snapshot_download(sys.argv[1], local_dir=sys.argv[2], headers={'Accept-Encoding':'identity'}, tqdm_class=ETAProgress)\n",
                    repository, str(folder),
                ], env=environment, check=True)
            if not complete(folder, flag):
                raise SystemExit(f"Model download is incomplete: {folder}")
        selected[flag] = str(folder.absolute())
        if len(found[flag]) > 1:
            print(f"Found {len(found[flag])} complete copies; using the newest config.", flush=True)
        print(f"{flag} {selected[flag]}", flush=True)
    command = list(module_command)
    for flag, folder in selected.items():
        command.extend([flag, folder])
    command.extend(experiment_args + ["--local-files-only"])
    if args.foreground:
        subprocess.run(command, cwd=project, check=True)
        return
    command.insert(0, "nohup")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as output:
        process = subprocess.Popen(command, cwd=project, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(f"Started PID {process.pid}\nDataset: {data_dir}\nResults: {output_dir}\nLog: {log}", flush=True)


if __name__ == "__main__":
    main()
