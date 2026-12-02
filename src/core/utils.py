# 公共工具
import os

def write_log(task_dir, msg):
    log_path = os.path.join(task_dir, "run.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

