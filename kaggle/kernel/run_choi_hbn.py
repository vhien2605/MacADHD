# Pipeline 2 (HBN): train Choi theo tập trẻ train (external_hbn/choi_jobs_hbn.py), 2×T4, mỗi GPU một worker.
import glob, os, shutil, subprocess, sys

src = glob.glob("/kaggle/input/**/external_hbn/choi_jobs_hbn.py", recursive=True)
assert src, "dataset chưa có bản HBN"
root = os.path.dirname(os.path.dirname(src[0]))
W = "/kaggle/working"
for name in os.listdir(root):
    p = os.path.join(root, name)
    (shutil.copytree(p, os.path.join(W, name), dirs_exist_ok=True) if os.path.isdir(p) else shutil.copy(p, W))
os.chdir(W)
subprocess.run(["nvidia-smi", "-L"])
import torch
n = max(torch.cuda.device_count(), 1)
cmd = [sys.executable, "-W", "ignore", "external_hbn/choi_jobs_hbn.py", "run", "--workers", str(n), "--max-hours", "10.8",
       "--features", "data/external/hbn/labels_hbn.csv", "--trials", "data/external/hbn/choi_trials_hbn.npz"]
procs = [subprocess.Popen(cmd + ["--worker", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in range(n)]
codes = [p.wait() for p in procs]
shutil.rmtree("data")
print("xong", codes, len(os.listdir("outputs/choi_jobs_hbn/scores")), "file điểm")
