"""Устойчивая загрузка моделей напрямую через curl -C - (HTTP Range resume).
Не зависит от etag/CDN-узлов, переживает обрывы. Кладёт файлы в models/<name>/."""
import os, sys, json, subprocess, time

MODELS = {
    "intfloat/multilingual-e5-base": "models/e5-base",
    "BAAI/bge-reranker-v2-m3": "models/bge-reranker-v2-m3",
    "Qwen/Qwen2.5-3B-Instruct": "models/qwen2.5-3b-instruct",
}
# не качаем дублирующие/ненужные форматы
SKIP_SUBSTR = ("onnx/", "openvino/", ".eval_results", "coreml", "/tf_", "flax_model",
               "rust_model", "pytorch_model.bin")  # safetensors хватает
SKIP_EXACT = (".gitattributes",)

def files_for(repo):
    url = f"https://huggingface.co/api/models/{repo}"
    for _ in range(10):
        r = subprocess.run(["curl", "-sL", "--connect-timeout", "30", url],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip().startswith("{"):
            d = json.loads(r.stdout)
            break
        time.sleep(3)
    else:
        raise RuntimeError(f"cannot fetch file list for {repo}")
    out = []
    has_st = any(f["rfilename"].endswith(".safetensors") for f in d["siblings"])
    for f in d["siblings"]:
        n = f["rfilename"]
        if n in SKIP_EXACT or n.endswith(".md"):
            continue
        if any(s in n for s in SKIP_SUBSTR):
            continue
        # если есть safetensors — пропускаем pytorch .bin шарды
        if has_st and n.endswith(".bin"):
            continue
        out.append(n)
    return out

def content_length(url):
    for _ in range(5):
        r = subprocess.run(["curl", "-sIL", "--connect-timeout", "30", url],
                           capture_output=True, text=True)
        if r.returncode == 0:
            # последний Content-Length в цепочке редиректов
            cl = None
            for line in r.stdout.splitlines():
                if line.lower().startswith("content-length:"):
                    cl = int(line.split(":", 1)[1].strip())
            if cl:
                return cl
        time.sleep(3)
    return None

def download(repo, dest):
    files = files_for(repo)
    print(f"[{repo}] файлов к загрузке: {len(files)}", flush=True)
    for n in files:
        url = f"https://huggingface.co/{repo}/resolve/main/{n}"
        path = os.path.join(dest, n)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        expected = content_length(url)
        tries = 0
        while True:
            have = os.path.getsize(path) if os.path.exists(path) else 0
            if expected and have >= expected:
                print(f"  ✓ {n} ({have} B)", flush=True)
                break
            tries += 1
            if tries > 500:
                print(f"  ! GAVE UP {n} ({have}/{expected})", flush=True)
                break
            # -C - : докачка; --retry внутри curl; таймаут на зависание скорости
            subprocess.run([
                "curl", "-sL", "-C", "-", "-o", path,
                "--connect-timeout", "30",
                "--speed-limit", "2000", "--speed-time", "30",  # <2KB/s 30s -> разрыв и повтор
                url,
            ])
            have2 = os.path.getsize(path) if os.path.exists(path) else 0
            if not expected:  # нет Content-Length — считаем по первому успешному
                if have2 > 0:
                    print(f"  ✓ {n} ({have2} B, без CL)", flush=True)
                    break
            if tries % 5 == 0:
                print(f"  … {n}: {have2}/{expected} (попытка {tries})", flush=True)
    print(f"[{repo}] ГОТОВО -> {dest}", flush=True)

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for repo, dest in MODELS.items():
        if only and only not in repo:
            continue
        download(repo, dest)
    print("ALL_DONE", flush=True)
