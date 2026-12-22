# Strata — универсальный запуск

**Все изменяемые параметры в начале**, исходные рабочие конфиги не перезаписываются.

```bash
cd ~/workspace/versions/Strata_sm61/Strata

(
set -e

# ===== НАСТРОЙКИ =====

export GPUS=15,14,13,12,11,10,9
export SPLIT=6,12,18,24,30,36
export CTX=320000
export MTP=3
export VISION=0
export KV=fp16
export PREFILL=256
export RESERVE=384
export PORT=8090

CPUS=0,1
RAM=4608M
SWAP=4G

# =====================

export D=/mnt/pm981/models/Strata/Qwen4-35B-A3B-Q8_0
export UNIT="strata-custom-$(date +%Y%m%d-%H%M%S)"

python3 - <<'PY'
import os, json
from pathlib import Path

e = os.environ
d = Path(e["D"])
c = json.loads((d / "run-7gpu-no-mtp-320k-own.json").read_text())
a = c["args"]

def arg(name, value):
    if name in a:
        a[a.index(name)+1] = str(value)
    else:
        a.extend([name, str(value)])

gpus = list(map(int, e["GPUS"].split(",")))
split = list(map(int, e["SPLIT"].split(",")))

assert 2 <= len(gpus) <= 8
assert len(set(gpus)) == len(gpus)
assert len(split) == len(gpus)-1
assert all(x < y for x,y in zip([0]+split, split+[40]))

c["gpu"] = gpus
c["env"]["CUDA_VISIBLE_DEVICES"] = e["GPUS"]
c["layer_split"] = e["SPLIT"]
c["parallel"] = 1
c["port"] = int(e["PORT"])

arg("--split-device", ",".join(map(str, range(1,len(gpus)))))
arg("--max-context", e["CTX"])
arg("--kv", e["KV"])
arg("--prefill", e["PREFILL"])
arg("--vram-reserve-mib", e["RESERVE"])

mtp = int(e["MTP"])
arg("--spec", mtp if mtp > 0 else 2)

if mtp > 0:
    path = str(d / "mtp-rt-q8")
    arg("--mtp", path)
    c.update(drafting="mtp", qwen4_mtp=path,
             qwen4_mtp_mode="on", qwen4_mtp_spec=mtp)

if e["VISION"] == "1":
    v = json.loads((d / "run-8gpu-mtp3-vision-262k.json").read_text())
    c["vision"] = v["vision"]

c["log"] = str(d / (e["UNIT"] + ".log"))
(d / (e["UNIT"] + ".json")).write_text(json.dumps(c, indent=2))
PY

systemd-run --user --scope --unit="$UNIT" \
    -p AllowedCPUs="$CPUS" \
    -p MemoryMax="$RAM" \
    -p MemorySwapMax="$SWAP" \
    -p MemoryHigh=infinity \
    python3 terminal/serve/server.py \
    --engine strata \
    --config "$D/$UNIT.json" \
    --host 0.0.0.0 \
    --port "$PORT"
)
```

### **Что менять**

| Параметр      | Назначение                              |
| ------------- | --------------------------------------- |
| `GPUS`        | Физические номера карт в нужном порядке |
| `SPLIT`       | Границы распределения 40 слоёв          |
| `CTX`         | Максимальный контекст                   |
| `MTP`         | 0 — без MTP, 3 — MTP=3                  |
| `VISION`      | 0 — без зрения, 1 — со зрением          |
| `PREFILL`     | Размер блока обработки входа            |
| `RESERVE`     | Резерв VRAM в МиБ                       |
| `PORT`        | Порт сервера                            |
| `CPUS`        | Разрешённые ядра CPU                    |
| `RAM`, `SWAP` | Ограничения системной памяти            |

При замене семи карт на другие семь достаточно изменить `GPUS`. При изменении количества карт нужно также менять `SPLIT`.

Блок сохраняет проверенные параметры движка, включая `--no-prefill-borrow`. Сам универсальный блок ещё не испытан, но исходные рабочие конфиги он не затрагивает.
