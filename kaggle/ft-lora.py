import glob, os, shutil, subprocess, sys, time
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
src = [p for p in glob.glob("/kaggle/input/**/src/fewshot.py", recursive=True)]
print("found:", src, flush=True)
root = os.path.dirname(os.path.dirname(src[0]))
W = "/kaggle/working/proj"
if not os.path.exists(W):
    shutil.copytree(root, W)
os.chdir(W)
subprocess.run("nvidia-smi; python -c 'import torch,transformers;print(torch.__version__,transformers.__version__)'", shell=True)
subprocess.run("pip install -q peft bitsandbytes 2>&1 | tail -2; pip list 2>/dev/null | grep -iE '^(peft|bitsandbytes|accelerate|transformers|torch) '", shell=True)

def sh(cmd, env=None, bg=False):
    print(f"\n### {time.strftime('%H:%M:%S')} {cmd}", flush=True)
    e = dict(os.environ, **(env or {}))
    if bg:
        return subprocess.Popen(cmd, shell=True, env=e)
    r = subprocess.run(cmd, shell=True, env=e)
    print(f"### exit {r.returncode} at {time.strftime('%H:%M:%S')}", flush=True)
    return r

def finish():
    subprocess.run("rm -rf /kaggle/working/out; mkdir -p /kaggle/working/out && cp -r results /kaggle/working/out/ && ls -R /kaggle/working/out | head -100", shell=True)
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-1.5B", allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"])
L = "cd src && python finetune.py --arch lora --model Qwen/Qwen2.5-1.5B --lr 2e-4 --epochs 2 --load-4bit --batch-size 8 --seeds 0 1"
cmd = lambda t: f"{L} --task {t} --sizes 1000 --ranks 4 8 16 32 && {L} --task {t} --sizes 100 500 3000 --ranks 16"
a = sh(cmd("sentiment"), env={"CUDA_VISIBLE_DEVICES": "0"}, bg=True)
b = sh(cmd("emotion"), env={"CUDA_VISIBLE_DEVICES": "1"}, bg=True)
a.wait(); b.wait()
finish()
