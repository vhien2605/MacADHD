# Kaggle (2×T4): giải thích điểm Choi theo pha (scripts/choi_explain_jobs.py) cho 5 job ngoài của seed 40 — v6: KHÔNG
# train, nạp trọng số đã lưu ở v5 (outputs/choi_explain/models), mốc chính = trial Ctrl thật. Mỗi GPU một worker.
import glob, os, shutil, subprocess, sys

src = glob.glob("/kaggle/input/**/choi_explain_jobs.py", recursive=True)
assert src and glob.glob("/kaggle/input/**/choi_explain/models/*.pt", recursive=True), "bản dataset cũ (chưa có trọng số)"
root = os.path.dirname(os.path.dirname(src[0]))
W = "/kaggle/working"
for name in os.listdir(root):
    p = os.path.join(root, name)
    (shutil.copytree(p, os.path.join(W, name), dirs_exist_ok=True) if os.path.isdir(p) else shutil.copy(p, W))
os.chdir(W)
shutil.rmtree("outputs/choi_jobs/scores", ignore_errors=True)   # điểm cũ không cần trong output
subprocess.run(["nvidia-smi", "-L"])
IDS = "261b57952a5a,863ba8b295b4,bce93afe1cf0,de4bcbea597c,fbdfa72ddf82"
cmd = [sys.executable, "-W", "ignore", "scripts/choi_explain_jobs.py", "--ids", IDS, "--trials", "data/choi_trials.npz",
       "--meta", "data/choi_trials_meta.csv", "--k-ctrl", "10", "--workers", "2",
       "--models", "outputs/choi_explain/models", "--out", "outputs/choi_explain_v6"]
procs = [subprocess.Popen(cmd + ["--worker", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in (0, 1)]
codes = [p.wait() for p in procs]
shutil.rmtree("data")
print("xong", codes, sorted(os.listdir("outputs/choi_explain_v6/phi")))
