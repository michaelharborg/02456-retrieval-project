"""One FiQA campaign: CPU preparation, one A100 run, validation-selected test."""
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import modal

HERE = Path(__file__).parent
SOURCE = HERE / "source"
ROOT = Path("/campaign")
COMMIT = "89b0b5c1d36dc91e57aa8d048e7622a70879f9c7"
VOLUME_NAME = "dpr-fiqa-a100-89b0b5c-20261128"
app = modal.App("dpr-fiqa-a100-89b0b5c")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "datasets==3.6.0",
                      "hydra-core==1.3.2", "scipy", "tqdm")
         .add_local_dir(str(SOURCE), remote_path="/source", copy=True))


def command(args, logfile, timeout):
    print("COMMAND", json.dumps(args), flush=True)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", HF_HOME="/campaign/hf", TOKENIZERS_PARALLELISM="false")
    with open(ROOT / logfile, "a", buffering=1) as output:
        output.write("COMMAND " + json.dumps(args) + "\n")
        proc = subprocess.Popen(args, cwd="/source", env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True)
        def copy_output():
            for line in proc.stdout:
                print(line, end="", flush=True)
                output.write(line)
        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            rc = 124
        reader.join(timeout=10)
        output.write(f"EXIT {rc}\n")
    print(f"EXIT {logfile}: {rc}", flush=True)
    volume.commit()
    if rc:
        raise RuntimeError(f"{logfile} failed or timed out: {rc}")


@app.function(image=image, volumes={"/campaign": volume}, timeout=10800,
              gpu="A100", cpu=8, memory=32768, retries=0)
def train():
    import torch
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
                                   "--format=csv"], text=True)
    print("GPU_IDENTITY\n" + gpu, flush=True)
    (ROOT / "gpu.txt").write_text(gpu)
    volume.commit()
    if count != 1 or "A100" not in names[0]:
        raise RuntimeError(f"Expected exactly one A100, got {names}")
    (ROOT / "status.json").write_text(json.dumps({"status": "training"}, indent=2))
    volume.commit()
    command([sys.executable, "-u", "train_dpr.py", "--config-name", "train_dpr_modernbert",
             "device=cuda", "base_path=/campaign", "output_dir=/campaign/output",
             "train.hard_negatives_file=/campaign/hard_negatives.json", "train.epochs=15"],
            "train.log", 9600)
    run = json.loads((ROOT / "output/hf_mean/run.json").read_text())
    if not run["finished"] or not run["history"] or run["selected_epoch"] is None:
        raise RuntimeError("Training did not finish with a validation-selected checkpoint")
    print("SELECTED_EPOCH", run["selected_epoch"], flush=True)
    command([sys.executable, "-u", "scripts/training_run_data.py", "evaluate",
             "--dataset", "fiqa", "--methods", "dpr", "--label", "dpr-a100",
             "--base-path", "/campaign", "--checkpoint", "/campaign/output/hf_mean",
             "--device", "cuda", "--out", "/campaign/evaluation.json"], "eval.log", 1000)
    import csv
    evaluation = json.loads((ROOT / "evaluation.json").read_text())
    with open('/source/experiments/fiqa-modernbert/metrics/eval.csv', newline='') as f:
        previous = [r for r in csv.DictReader(f) if r['method'] == 'dpr-modernbert' and r['k'] == '10']
    comparison = {'previous': previous, 'current': {s: evaluation['methods']['dpr-a100'][s]
                  for s in ('val', 'test')}, 'selected_epoch': run['selected_epoch']}
    (ROOT / "comparison.json").write_text(json.dumps(comparison, indent=2))
    (ROOT / "status.json").write_text(json.dumps({"status": "completed", "selected_epoch": run["selected_epoch"]}, indent=2))
    volume.commit()
    print("CAMPAIGN_COMPLETED", flush=True)


@app.function(image=image, volumes={"/campaign": volume}, timeout=16200, cpu=8, memory=32768, retries=0)
def prepare_and_launch():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "campaign.json").write_text(json.dumps({"source_commit": COMMIT, "volume": VOLUME_NAME,
        "dataset": "vibrantlabsai/fiqa main, original dataset splits via repo Corpus",
        "gpu": "one A100", "gpu_timeout_seconds": 10800, "train_timeout_seconds": 9600,
        "eval_timeout_seconds": 1000, "epochs": 15, "epoch_definition": "full training question pass",
        "recipe": "config/train_dpr_modernbert.yaml; overrides: device, base_path, output_dir, hard_negatives_file, epochs=15",
        "seed": 0, "selection": "validation nDCG@10, patience 3", "test_evaluations": 1,
        "mining": "repo BM25 k1=0.9 b=0.4 depth=30, excludes all val/test gold passages; sample one from top 10",
        "previous": "experiments/fiqa-modernbert/metrics/eval.csv; previous run commit e0312795e8225d0b8d028d4793fc309771ea6183"}, indent=2))
    try:
        command([sys.executable, "-u", "scripts/mine_hard_negatives.py", "--dataset", "fiqa",
                 "--base-path", "/campaign", "--out", "/campaign/hard_negatives.json"], "mining.log", 3600)
        command([sys.executable, "-u", "-c", "from huggingface_hub import snapshot_download; snapshot_download('answerdotai/ModernBERT-base')"], "model-download.log", 1200)
        print("CPU_PREPARATION_COMPLETE; requesting one A100", flush=True)
        train.remote()
    except BaseException as exc:
        (ROOT / "status.json").write_text(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        volume.commit()
        print("CAMPAIGN_FAILED", str(exc), flush=True)
        raise


@app.local_entrypoint()
def main():
    call = prepare_and_launch.spawn()
    print("ORCHESTRATOR_CALL_ID", call.object_id, flush=True)
    call.get()
