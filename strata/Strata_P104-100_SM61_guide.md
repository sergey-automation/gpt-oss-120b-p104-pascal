# Strata SM 6.1 на NVIDIA P104-100: сборка, настройка и проверка

**Практический отчёт и инструкция воспроизведения, 20–21 декабря 2026 года.**

Успешная конфигурация: **8 × NVIDIA P104-100 8 ГиБ, Qwen4-35B-A3B Q8_0 + PLE BF16, KV FP16, контекстное окно до 262 144 токенов, всего 8 ГБ оперативной памяти ПК.** Первоначальный тест с окном 35 000 токенов описан в разделах 5–7. Позднее протестирован запуск с окном 262 144 токена и промптами до 131 072 токенов. Подтверждены три конфигурации длинного окна: **без отдельного MTP** — PP до 1311,3 ток/с, **с MTP Q8_0, `--spec 3`** — PP до 1216,2 ток/с и TG до 55,1 ток/с; **с MTP=3 Q8_0 и подключённым зрением BF16 на CPU** — PP до 1214,4 ток/с и TG до 52,0 ток/с при генерации 500 токенов (промпты от 256 до 131 072 токенов). Запуск изображения также успешно завершён; сервер со зрением работает на порту 8090 (раздел 10). Для длинного окна критически важен `--no-prefill-borrow`: он сохраняет отдельные рабочие буферы prefill. Для MTP дополнительно требуется проверка размещения всех экспертов; на нашем ПК это потребовало ручного разделения слоёв 5/5/5/5/5/5/6/4 (раздел 9).

**Маршрут воспроизведения:** сборка и подготовка основной модели — разделы 3–4; создание базового конфига — 5.1; запуск 262K без MTP — 8.2; запуск 262K с MTP=3 Q8_0 — дополнительно 4.5 и 9.2. Подключение зрения к проверенному MTP-конфигу, порт 8090 — 10.1–10.2. Единый тест и архивирование для трёх конфигураций, включая серию по 500 выходных токенов, — 8.4; результаты со зрением — 10.3. Сравнение скоростей и проверка падения Prefill — 8.1 и 9.3–9.4. Первоначальный режим 35K оставлен для справки.

Это не оригинальная сборка Strata без изменений. Использован сторонний порт для Pascal SM 6.1 и дополнительная локальная правка совместимости с NVCC 12.0. Основной драйвер, существующая CUDA и другие сборки inference-движков не заменялись. Документ не содержит данных доступа или адресов частной сети.

## 1. Источники и версии

| Источник | Ссылка и назначение |
|---|---|
| Публикация, с которой начался эксперимент | [r/LocalLLaMA — port Strata to GTX 1080 Ti (SM 6.1)](https://old.reddit.com/r/LocalLLaMA/comments/1yguc6l/i_ported_strata_to_the_gtx_1080_ti_sm_61/) |
| Основной движок | [Niko1221/Strata](https://github.com/Niko1221/Strata) |
| Проверенная базовая ревизия | [Strata commit 781d7d5](https://github.com/Niko1221/Strata/tree/781d7d5) |
| Сторонний порт и оптимизации Pascal | [7mz4-dev/sm_61-Strata-Special-Kernels](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels) |
| Патчи SM 6.1 | [sm61/patches](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/tree/main/sm61/patches) |
| Подготовка модели Qwen4 | [Strata: QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md) |
| Описание параметров движка | [Strata: DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md) |
| Публичный GGUF-репозиторий с нужной схемой файлов | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

Базовый коммит Strata был checkout `781d7d5` (в журнале: `781d7d55a`). Исполняемый файл сообщает **strata 0.1.73**.

Точная ревизия стороннего репозитория патчей и SHA-256 исходных GGUF в эксперименте не были зафиксированы. Ссылки на ветку `main` могут со временем меняться. Для повторения желательно записать `git rev-parse HEAD` обоих репозиториев и контрольные суммы своих моделей. Локальное имя исходной папки моделей содержало `Huihui-Qwen4-35B-A3B/unsloth`; это не подтверждает точный HF ID или идентичность весов с актуальной публичной версией. Для точного сравнения нужны те же GGUF.

## 2. Проверенное оборудование и ПО

| Параметр | Значение |
|---|---|
| GPU | 8 × NVIDIA P104-100, Compute Capability 6.1, около 7,93 ГиБ доступного объёма каждой карты |
| Суммарная номинальная VRAM | 64 ГБ |
| CPU | Intel Core i5-7500, 4 физических/логических ядра |
| Системная RAM | 8 ГБ, Linux видит 7,6 ГиБ |
| Swap | 23 ГиБ |
| Интерфейс GPU на тестовом ПК | PCIe Gen1 ×1 |
| ОС | Ubuntu 24.04.4 LTS |
| Драйвер NVIDIA | 535.309.01 |
| NVCC | 12.0.140, `/usr/bin/nvcc` |
| CUDA, сообщаемая nvidia-smi | 12.2 (это не версия установленного компилятора) |
| Загруженные CUDA-библиотеки | libcudart, libcublas, libcublasLt из уже существующей установки CUDA 12.4 |
| CMake / Ninja / GCC | 3.28.3 / 1.11.1 / 13.3.0 |
| Python | Python 3, существующее виртуальное окружение |

Исходный порт рекомендует CUDA 12.8 и более новый драйвер. Описанная ниже дополнительная правка позволила собрать движок старым NVCC 12.0 на проверенном ПК. Не следует считать такое сочетание драйвера и библиотек гарантированно совместимым со всеми системами — оно проверено именно на этой машине.

Проверка предпосылок:

```bash
nvidia-smi
nvcc --version
which nvcc
cmake --version
ninja --version
c++ --version
free -h
df -h
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

Перед запуском не должно быть второго inference-сервера или иных тяжёлых GPU-задач. Останавливайте только свои процессы штатным способом. Не убивайте графический сервер и неизвестные процессы.

## 3. Получение кода и сборка

### 3.1. Отдельная директория, не затрагивающая другие сборки

```bash
mkdir -p "$HOME/workspace/versions/Strata_sm61"
cd "$HOME/workspace/versions/Strata_sm61"

git clone https://github.com/Niko1221/Strata.git
git clone https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels.git

cd Strata
git checkout 781d7d5
git rev-parse HEAD
git -C ../sm_61-Strata-Special-Kernels rev-parse HEAD

git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-port.patch
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-iqtypes-sm61.patch
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-turbo-opt.patch
```

Все три сторонних патча в этом порядке применились без ошибок на исходной ревизии. Если сегодняшняя версия патчей не применяется — не используйте принудительное применение; сначала найдите совместимую ревизию пакета патчей.

### 3.2. Наша правка совместимости с NVCC 12.0

В `engine/src/kernels/cuda/iq_kernels.cu` старый NVCC сообщил об использовании неполного типа при инстанцировании `DotG<TG, 1>::f(...)` в `native_gu_fused_kernel`. Сначала ошибка возникла для типа 8 (Q8_0); специализация только для этого типа перенесла ошибку на следующий тип. Окончательное решение — определить первичный шаблон `DotG`, используя уже существующий общий путь `Fmt<TY>::dot`.

Для чистой копии после трёх указанных патчей выполните:

```bash
python3 - <<'PY'
from pathlib import Path

p = Path("engine/src/kernels/cuda/iq_kernels.cu")
s = p.read_text()
old = "template<int TY, int SG> struct DotG;"
new = """template<int TY, int SG> struct DotG {
    __device__ static __forceinline__ float f(
        const uint8_t* vbq, const block_q8_1* bq8_1,
        int kbx, int iqs, const void*) {
        return Fmt<TY>::dot(vbq, bq8_1, kbx, iqs);
    }
};"""

assert s.count(old) == 1, "Неожиданная ревизия исходника или правка уже внесена"
assert "struct DotG<8, SG>" not in s, "Удалите промежуточную локальную специализацию DotG<8, SG>"
p.write_text(s.replace(old, new, 1))
print("Added NVCC 12.0 DotG compatibility fallback")
PY
```

Существующие специализированные `DotG` не заменяются. Начинать сразу с этой правки, а не с промежуточного варианта только для Q8_0. Для версии CUDA, в которой исходный порт собирается без неё, эта локальная правка может быть не нужна.

**Граница проверки:** правка обеспечила успешную сборку и последующий запуск Q8_0; независимые тесты численной идентичности всех IQ-форматов и CUDA-ядер не проводились.

### 3.3. Конфигурация и компиляция

```bash
cmake -S engine -B build-sm61 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_EXPERIMENTAL_SM60=ON \
    -DSTRATA_GEOMETRY=q4_lite

set -o pipefail
cmake --build build-sm61 --target strata -j 4 2>&1 | tee build-sm61.log

./build-sm61/strata --version
ldd ./build-sm61/strata | grep -E 'cuda|not found'
```

Ожидаемый результат: `strata 0.1.73`, отсутствуют `not found` в зависимостях. Предупреждения NVCC о недостижимых циклах не остановили сборку. Не путайте готовность CMake с успешной компиляцией и линковкой.

Python: в эксперименте использовался уже имеющийся venv. На новой машине можно создать отдельный venv; при наличии файла зависимостей этой ревизии установить его содержимое:

```bash
python3 -m venv .venv
source .venv/bin/activate
if [ -f terminal/requirements.txt ]; then
    python3 -m pip install -r terminal/requirements.txt
fi
```

Точный `pip freeze` исходного окружения не сохранился. При ошибке импорта используйте зависимости инструментов именно выбранной ревизии Strata; не устанавливайте автоматически CUDA 13 или другой CUDA Toolkit ради Python-зависимостей. При необходимости пакеты `numpy` и `gguf` устанавливаются в это виртуальное окружение, не в системный Python.

## 4. Подготовка модели Qwen4-35B-A3B Q8_0

В эксперименте уже имелись модели GGUF для llama.cpp. Для Strata не требуется повторно квантовать модель; необходимо подготовить представление trunk из 40 слоёв, компактный compatibility pack, токенизатор и профиль экспертов.

### 4.1. Какие файлы нужны

| Исходный файл | Использование |
|---|---|
| `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | Основные веса, около 36 ГиБ; источник trunk |
| `BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf` | Таблица PLE в BF16, около 39 ГиБ; читается напрямую из исходного файла |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | Имелся на диске (около 21 ГиБ), но не использовался в данном запуске, поскольку выбрана PLE BF16 |
| `mmproj-BF16.gguf` | Визуальный энкодер (около 861 МиБ); не нужен в чисто текстовых конфигурациях 35K/262K, необходим для варианта Vision из раздела 10 |

Публичная схема файлов: [Q8_0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0) и [BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/BF16). Не смешивайте таблицу PLE и веса несовместимых ревизий или вариантов модели.

Укажите собственные пути. Ниже переносимый пример расположения каталогов, а не данные конкретного ПК:

```bash
cd "$HOME/workspace/versions/Strata_sm61/Strata"

export STRATA_ROOT="$PWD"
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-GGUF"
export STRATA_DIR="$HOME/models/Strata/Qwen4-35B-A3B-Q8_0"

mkdir -p "$STRATA_DIR"

test -r "$MODEL_DIR/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
test -r "$MODEL_DIR/BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf"

df -h "$STRATA_DIR"
```

Если файлы уже загружены, на целевом диске нужно дополнительно предусмотреть место для trunk (порядка 36 ГиБ), pack и логов. Если скачивать только два нужных исходника и хранить их вместе с trunk, это порядка 112 ГиБ плюс запас, сборка и Python-окружение. Рекомендуется не менее 130 ГиБ свободного места для такой новой раскладки. Полный набор всех квантов и шардов требует больше.

### 4.2. Представление trunk: 40 слоёв, без встроенного MTP

```bash
python3 terminal/tools/qwen4_split_gguf.py \
    --gguf "$MODEL_DIR/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
    --out "$STRATA_DIR/trunk40-Q8_0.gguf"
```

Результат фактического запуска: `1021 tensors, trunk 40 (+1 MTP left out), 320 splits`.

Инструмент отделяет рабочие 40 слоёв от дополнительного MTP-блока и преобразует объединённые представления некоторых тензоров в структуру, ожидаемую Strata. Исходная квантовка Q8_0 основных весов сохраняется. MTP-слой не включён в trunk; для варианта с MTP он подготавливается отдельно из того же исходного GGUF по разделу 4.5.

### 4.3. Создание compatibility pack и токенизатора

```bash
python3 terminal/tools/iq_pack.py \
    --gguf "$STRATA_DIR/trunk40-Q8_0.gguf" \
    --out "$STRATA_DIR/pack" \
    --compat-bf16

ls -lh "$STRATA_DIR/pack"
```

В проверенном результате присутствовали:

- `dense.bin` — около 741 МиБ;
- `compat-bf16.json`, `conversions.json`, `index.txt`;
- `native_experts.txt` — описание экспертов, остающихся в GGUF;
- `tokenizer/` — токенизатор с vocab 248 320 и 247 587 merges.

Отдельного большого `experts.bin` не было: native-эксперты читаются из GGUF. Небольшой pack и исходный trunk должны оставаться доступными на протяжении работы сервера.

### 4.4. Профиль экспертов: 40 × 256

```bash
python3 terminal/tools/make_profile.py \
    --no-base --n-layer 40 --n-expert 256 \
    --out "$STRATA_DIR/expert-profile.bin"
```

Это равномерный список из 10 240 пар «слой, эксперт», а не обученный профиль маршрутизации по реальному датасету. При восьми картах кеш вместил **все 10 240 экспертов**, поэтому выбор порядка по частоте здесь не критичен.

### 4.5. Дополнительная подготовка MTP Q8_0 (только для запуска с MTP)

MTP (Multi-Token Prediction) — отдельная дополнительная предсказывающая часть модели. Он извлекается из 41-го блока (`blk.40`) **исходного первого шарда Q8_0**, а не из уже подготовленного trunk. Исходные веса экспертов MTP в этом шарде имеют формат Q8_0; блок содержит также тензоры F32 и BF16. Для рабочего варианта не требуется скачивать или квантизовать другую модель.

```bash
cd "$STRATA_ROOT"

python3 terminal/tools/qwen4_mtp_rt.py \
    --gguf "$MODEL_DIR/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
    --out "$STRATA_DIR/mtp-rt-q8" \
    --experts q8_0

ls -lh "$STRATA_DIR/mtp-rt-q8"
```

Реальный результат упаковки: `experts.bin 855638016 B [native Q8_0/Q8_0]` (816 МиБ), `dense.bin 67713024 B (26 tensors)` (около 64,6 МиБ). Требуется также сгенерированное описание формата `experts.txt`; каталог сохраняется полностью. При запуске под 262K с `--spec 3` движок сообщил 1436 МиБ общей VRAM для MTP, включая экспертов, плотные веса и прочие выделения. Это не размер файла на диске.

Проверенный конвертер на данной ревизии принимает `--experts {native,iq4_nl,q4_0,q8_0}`. Не добавляйте `--strip-unused-embd`: эта версия его не принимает. IQ4_NL также был упакован (432 МиБ экспертов), но не использовался в приведённых замерах. FP16-вариант MTP не реализован и не проверен; деквантизация Q8 в FP16 не восстановила бы исходную точность. Параметры `--mtp-q4 all` и сокращённый словарь MTP из примера автора порта в нашем тесте не использовались.

## 5. Успешная исходная настройка для 8 ГБ RAM и восьми P104-100 (окно 35K)

Главное отличие от первых неудачных запусков — ограниченная глубина буферов RAM для передачи экспертов в GPU, меньше CPU-потоков, небольшая порция prefill и отсутствие мягкого cgroup-лимита, который вызывал непрерывное освобождение памяти.

| Параметр | Рабочее значение |
|---|---|
| GPU / разделение | 0–7 / auto, по пять слоёв на каждую карту в измеренном запуске |
| Контекстное окно | 35000 |
| KV cache | FP16 |
| Prefill | 256 |
| Эксперты | `--mmap-experts`, `--expert-cache auto` |
| `--pool-workers` | 1 (CPU-пул, не число клиентов) |
| Пользовательские сессии | `parallel: 1` в JSON, последовательные запросы |
| `STRATA_STAGER_RING` | 8 |
| `STRATA_STAGER_THREADS` | 2 |
| `STRATA_PREFILL_WARM` | 0 |
| `STRATA_NO_ARENA_THP` | 1 |
| `--vram-reserve-mib` | 384 |
| `--pcie-frac` | 0 |
| `--spec` | 2 |
| Тайм-аут готовности в run config | 2400 секунд |
| CPU cgroup | AllowedCPUs=0,1 |
| MemoryMax | 4608M (4,5 ГиБ) |
| MemorySwapMax | 4G |
| MemoryHigh | infinity |

`--spec 2` не означает подключённый MTP-драфтер. Весов MTP и аргумента `--mtp` в конфигурации нет, а встроенный дополнительный слой был исключён при подготовке trunk. По документации Qwen4 этот режим может использовать lookup drafting (предложение продолжения по совпадениям в контексте); его вклад отдельно не измерялся. Общее сообщение оболочки «Drafting: MTP» само по себе не доказывает работу настоящего MTP.

### 5.1. Запись переносимого run config

Сначала задайте `STRATA_ROOT`, `MODEL_DIR` и `STRATA_DIR` из раздела 4.1 в текущем терминале. Активируйте Python-окружение.

```bash
python3 - <<'PY'
import os
import json
from pathlib import Path

root = Path(os.environ["STRATA_ROOT"]).resolve()
model = Path(os.environ["MODEL_DIR"]).resolve()
out = Path(os.environ["STRATA_DIR"]).resolve()
out.mkdir(parents=True, exist_ok=True)

trunk = out / "trunk40-Q8_0.gguf"
ple = model / "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf"
pack = out / "pack"
profile = out / "expert-profile.bin"
exe = root / "build-sm61/strata"

for p in (exe, trunk, ple, pack / "tokenizer", profile):
    if not p.exists():
        raise FileNotFoundError(p)

cfg = {
    "exe": str(exe),
    "cwd": str(root),
    "model_name": "Qwen4-35B-A3B-Q8_0",
    "tokenizer": str(pack / "tokenizer"),
    "log": str(out / "server-8gpu-lowram.log"),
    "gpu": list(range(8)),
    "cuda": 12,
    "layer_split": "auto",
    "parallel": 1,
    "engine_ready_s": 2400,
    "args": [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(ple),
        "--expert-profile", str(profile),
        "--expert-cache", "auto",
        "--max-context", "35000",
        "--kv", "fp16",
        "--prefill", "256",
        "--spec", "2",
        "--vram-reserve-mib", "384",
        "--pcie-frac", "0",
        "--mmap-experts",
        "--pool-workers", "1"
    ],
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_NO_ARENA_THP": "1",
        "STRATA_PREFILL_WARM": "0",
        "STRATA_STAGER_RING": "8",
        "STRATA_STAGER_THREADS": "2",
        "STRATA_ENGINE_READY_S": "1800"
    }
}

p = out / "run-8gpu-lowram.json"
p.write_text(json.dumps(cfg, indent=2) + "\n")
print(p)
PY
```

Поле `engine_ready_s` в JSON важно: ранее установка только переменной окружения в секции `env` не изменила 900-секундный тайм-аут оболочки. Архитектуру оболочка определяла автоматически как `qwen4exp`.

Поле `"parallel": 1` сохранено во всех конфигах как запрос режима одной пользовательской сессии на максимальное окно. Не путать его с `--pool-workers 1` (число CPU-воркеров). Фактическое число серверных слотов отдельной строкой журнала не подтверждено; подтверждены последовательные тесты одним клиентом с полным заданным лимитом контекста и отсутствие конкурирующих запросов. Не добавляйте непроверенные CLI-параметры ради принудительного числа слотов.

### 5.2. Запуск с ограничениями Linux

Для воспроизведения нужен systemd с действующим пользовательским менеджером и поддержкой cgroups v2. На четырёхъядерном тестовом ПК ядра 0–1 отведены Strata, ядра 2–3 не использовались ей. На машине с другой нумерацией CPU выбирайте существующие ядра, оставляя ресурсы ОС.

```bash
cd "$STRATA_ROOT"

systemd-run --user --scope --unit=strata-lowram \
    -p AllowedCPUs=0,1 \
    -p MemoryMax=4608M \
    -p MemorySwapMax=4G \
    -p MemoryHigh=infinity \
    python3 terminal/serve/server.py \
    --engine strata \
    --config "$STRATA_DIR/run-8gpu-lowram.json" \
    --host 127.0.0.1 \
    --port 8100
```

В эксперименте сервер слушал все интерфейсы; для публикации инструкции безопаснее оставить loopback. Чтобы подключаться с другого компьютера, используйте свой адрес интерфейса и ограничьте доступ доверенной сетью. **Не публикуйте сервер без аутентификации в интернет.**

После строки `ready` локальный веб-интерфейс: http://127.0.0.1:8100/ . API: http://127.0.0.1:8100/v1 .

При ошибке `Unit ... was already loaded or has a fragment file` убедитесь, что предыдущий сеанс завершился; остановите старый scope и используйте новое имя. Не запускайте две копии одновременно.

### 5.3. Контроль RAM и остановка

Во втором терминале:

```bash
CG="/sys/fs/cgroup$(systemctl --user show strata-lowram.scope -p ControlGroup --value)"
cat "$CG/memory.current"
cat "$CG/memory.peak"
cat "$CG/memory.swap.current"
cat "$CG/memory.events"
cat "$CG/memory.pressure"
free -h
nvidia-smi
```

Остановка всей группы процессов этого запуска:

```bash
systemctl --user stop strata-lowram.scope
```

Cgroup-ограничение предотвращает безграничное потребление памяти обычными процессами, но не гарантирует защиту от зависания драйвера или неучтённых системных выделений памяти. Не повышайте MemoryMax вслепую на ПК с 8 ГБ RAM.

### 5.4. Что подтвердилось после запуска

- Пять слоёв на каждую из восьми GPU, суммарно 40 слоёв.
- 1280 экспертов на карту, кеш около 3,98 ГиБ на карту.
- Все 10 240 экспертов находятся в GPU-кешах; их полный объём — около 31,88 ГиБ.
- Все 40 слоёв используют INT8-путь prompt kernels; это не означает изменение формата исходных Q8_0 весов.
- При prefill 256 движок выделил собственные prompt buffers около 0,35 ГиБ VRAM на карту вместо заимствования слотов экспертов.
- Около пяти минут до готовности, без зависания Linux в данном запуске.

| Измерение после READY | Значение |
|---|---:|
| memory.current (cgroup) | 4 830 638 080 байт ≈ 4,499 ГиБ |
| memory.peak (cgroup) | 4 831 838 208 байт ≈ 4,500 ГиБ |
| memory.swap.current | 129 433 600 байт ≈ 123,4 МиБ |
| MemAvailable (вся ОС) | 1,8 ГиБ |

Это учёт cgroup, включая файловый кеш, а не только RSS процесса или память GPU. Пик почти совпадает с заданным лимитом. Запас внутри cgroup мал; длинные запросы и другие модели необходимо проверять отдельно.

## 6. Неудачные шаги и выводы

| Попытка | Фактический результат | Вывод |
|---|---|---|
| Сборка исходных SM 6.1 патчей NVCC 12.0 | Неполный тип в `DotG<TG,1>::f` | Требовалась дополнительная локальная совместимая реализация первичного шаблона |
| Специализация только `DotG<8,SG>` | Следующая ошибка на другом типе, сборка не завершилась | Нужен общий fallback, а не добавление частных специализаций по одной |
| 6 GPU, контекст 35K, prefill 4096 | Эксперты поместились в кеши GPU; старт пытался заимствовать 2964 слота кеша для prompt path (~9,24 ГиБ суммарной VRAM), без RAM-копий. ОЗУ исчерпана, ядро Linux завершило процессы | Не считать достаточную VRAM гарантией старта на 8 ГБ RAM; в том первом запуске также работал второй inference-движок |
| 12 и 10 GPU (auto и ручное разделение) | Немедленный exit code 2 на проверке `--layer-split` | Лимит самой реализации: `SplitDrive::kMax = 8` в `engine/src/program/generate.cpp`. GPU0 + максимум 7 последующих стадий. Не связано с драйвером или `--mmap-experts` |
| 8 GPU, prefill 4096 | Снова сильное давление на память: MemAvailable около 86 МиБ, Shmem около 5,33 ГиБ при свободном swap около 21 ГиБ | Простое увеличение количества карт не устранило проблему; точный источник первоначального роста Shmem не установлен |
| 8 GPU, prefill 256, mmap, лимит 4 ГиБ, MemoryHigh=3500M | Все эксперты разместились в VRAM, но memory guard постоянно делал паузы; 51 пауза заняла 598 секунд, выход по тайм-ауту после 1217 секунд | Мягкий MemoryHigh создавал давление на память; увеличение тайм-аута само по себе проблему не устранило |
| Отключение прогрева и увеличение тайм-аута, тот же мягкий лимит | Повторились паузы; у cgroup зафиксировано 572 078 событий high, ещё без OOM | Причина торможения на этой стадии была подтверждена счётчиками cgroup |
| Снятие MemoryHigh при сохранении MemoryMax=4G | Ядро подтвердило `CONSTRAINT_MEMCG`: процесс strata-host убит cgroup OOM killer | Это не авария драйвера и не обычный timeout; жёсткий лимит был достигнут |
| Следующий запуск со stager ring 8, 2 stager threads, 1 pool worker, лимитом 4,5 ГиБ и swap 4 ГиБ без MemoryHigh | READY, затем успешно выполнены тестовые запросы | Проверенная рабочая комбинация, описанная в разделе 5 |
| 262K без MTP, без `--no-prefill-borrow` | CUDA7 заимствовала 131 слот экспертов (0,41 ГиБ); PP на 128K 529,2 ток/с | Добавление `--no-prefill-borrow` восстановило PP до 1302,5 ток/с. Контекст, KV и chunk неизменны |
| MTP=3 Q8_0 при 262K без `--no-prefill-borrow` | PP на 128K 353,6 ток/с | Старый замер нельзя считать показателем оптимизированного режима MTP. Нужны собственные буферы и полная резидентность экспертов |
| MTP=3 Q8_0 при 262K с `--no-prefill-borrow`, auto split | На CUDA7 только 1052 из 1280 экспертов, всего 10 012 из 10 240; сервер поднялся | Одних собственных буферов недостаточно: нужно перераспределить слои, не снижая контекст |
| MTP=3 Q8_0 при 262K с `--no-prefill-borrow` и ручным разделением 5/5/5/5/5/5/6/4 | Все 10 240 экспертов резидентны, PP до 1216,2 ток/с, TG до 55,1 ток/с | Рабочая конфигурация из раздела 9 |

Ограничение числа GPU найдено в коде:

```cpp
struct SplitDrive {
    static constexpr int kMax = 8;
    // ...
};
```

Не следует просто менять проверку: структура содержит массивы на `kMax`, а другие ограничения нужно проверять отдельно. Поддержка 12 GPU не реализовывалась, пересборка с изменённым лимитом не тестировалась.

**Важное ограничение эксперимента:** успешный запуск отличается от предыдущих сразу несколькими параметрами (глубина stager ring, число потоков, MemoryMax и MemorySwapMax). Поэтому успех нельзя количественно приписать только одной из настроек. Оценка экономии от уменьшения каждого буфера отдельно не измерялась.

## 7. Проверка и результаты скорости при окне 35K

После READY выполнены восемь последовательных запросов, без параллельных клиентов, с уникальными префиксами, до 50 новых токенов каждый. Промпты — синтетические списки общеупотребительных технических слов. Количество входных токенов подбиралось через `POST /v1/messages/count_tokens`, итоговое число проверялось по журналу движка. Скорость получена из `GET /v1/status`, `last_timings`. У большинства запросов 50 токенов были потрачены на размышления модели; это измерение производительности генерации, не оценка качества ответа.

| Фактический промпт, токенов | PP / prefill, ток/с | TG / decode, ток/с |
|---:|---:|---:|
| 256 | 143,8 | 50,7 |
| 512 | 264,9 | 51,5 |
| 1024 | 447,1 | 50,2 |
| 2048 | 676,6 | 47,9 |
| 4096 | 902,1 | 48,2 |
| 8192 | 1098,6 | 41,2 |
| 16384 | 1223,9 | 36,7 |
| 29901 | 1285,0 | 45,9 |

Модель: Q8_0 + PLE BF16, KV FP16, 8 × P104-100, размер prefill 256, без подключённого MTP. Последний запрос уложился в 30 000 токенов вместе с выходом 50 токенов. Это одна серия измерений, а не среднее по множеству повторов. В старом llama.cpp использовались другие длины окна контекста и количество GPU, поэтому строгий A/B этой серией не доказан.

### Воспроизведение тестовой серии

Ниже — тот же принцип теста с исправленным отображением длины. Выполните в другом терминале после запуска сервера; при ошибке скрипт прекращает дальнейшие запросы. Не изменяет настройки сервера.

```bash
python3 -u - <<'PY'
import json
import random
import uuid
import urllib.request

URL = "http://127.0.0.1:8100"

def api(path, data=None):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
    )
    with urllib.request.urlopen(req, timeout=3600) as response:
        return json.load(response)

model = api("/v1/models")["data"][0]["id"]

def test(target, new_tokens):
    words = random.Random(target).choices(
        "engine system data memory network process control "
        "machine input output model speed device power "
        "signal monitor buffer layer compute test".split(),
        k=target
    )
    tag = uuid.uuid4().hex

    def body(n):
        return {
            "model": model,
            "messages": [{
                "role": "user",
                "content": tag + "\n" + " ".join(words[:n]) +
                    "\nWrite a detailed technical explanation of this list."
            }]
        }

    lo, hi = 0, target
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n = api("/v1/messages/count_tokens", body(mid))["input_tokens"]
        if n <= target:
            lo = mid
        else:
            hi = mid - 1

    data = body(lo)
    data.update(max_tokens=new_tokens, temperature=0)
    result = api("/v1/messages", data)
    timing = api("/v1/status").get("last_timings", {}) or {}
    usage = result.get("usage", {})
    print(
        f'{target:6} | processed {timing.get("prompt_n", "?")} | '
        f'gen {usage.get("output_tokens", "?")} | '
        f'PP {timing.get("prompt_per_second", 0):8.2f} | '
        f'TG {timing.get("predicted_per_second", 0):8.2f} | '
        f'cache {timing.get("cache_n", 0)}',
        flush=True
    )

print("Warm-up...")
test(128, 16)

for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 29900):
    test(n, 50)
PY
```

Примечание: исходный скрипт ошибочно отображал `usage.input_tokens = 1` у всех запросов. Это расхождение поля API с фактически обработанной длиной, а не признак того, что тесты выполнялись на одном токене: журнал сервера прямо показывал 256, 512, 1024, …, 29 901 входных токенов. Для доверенного размера промпта сверяйте `server-8gpu-lowram.log` и счётчики движка. Скорости в таблице — результат фактической серии.

## 8. Подтверждённый запуск с окном 262 144 токена (262K)

Испытание без отдельного MTP 21 декабря 2026 года на той же сборке Strata 0.1.73, восьми P104-100 и Qwen4-35B-A3B Q8_0 + PLE BF16. Окно — 262 144 токена (256 Ki-токенов), максимальный **фактически проверенный промпт** — 131 072 токена. Заполнение всего окна 262 144 токена не тестировалось.

### 8.1. Почему простое увеличение контекста замедлило prefill

В исходном рабочем конфиге заменили только `--max-context 35000` на `262144` и имя журнала. Реальные строки запуска подтвердили: остальные аргументы совпадали. Отдельный MTP-драфтер в обеих конфигурациях отсутствовал, `--spec 2` оставался.

При 35K каждая карта выделяла собственные буферы prefill. При 262K CUDA7 стала заимствовать **131 из 1280 слотов кеша экспертов** (0,41 ГиБ). В обоих случаях основной кеш в режиме decode вмещал все 10 240 экспертов, распределение оставалось по 5 слоёв на GPU, prompt kernels использовали INT8 на всех 40 слоях.

В журнале медленного запуска:

```text
strata generate: every expert is in the GPU caches (10240 of 10240)
strata serve:   CUDA7 prompt path borrows 131 of its 1280 slots (0.41 GiB)
```

| Промпт, токенов | PP 35K | PP 262K с заимствованием | PP 262K без заимствования |
|---:|---:|---:|---:|
| 4096 | 902,1 | 324,0 | 911,7 |
| 8192 | 1098,6 | 387,8 | 1098,6 |
| 16384 | 1223,9 | 445,8 | 1227,1 |

После добавления только `--no-prefill-borrow` к конфигу 262K производительность восстановилась. Это подтверждает связь просадки с использованием кеша экспертов для буферов prefill. Фактическое количество повторных чтений экспертов с SSD отдельно не измерялось.

Проверка поддержки параметра в выбранной ревизии:

```bash
cd "$STRATA_ROOT"
grep -nE 'no-prefill-borrow|STRATA_SPLIT_OWN' engine/src/program/generate.cpp
```

Этот аргумент включает `o.no_prefill_borrow` и резервирует собственные буферы на всю сессию. Переменная `STRATA_SPLIT_OWN=1` также существует, но **в успешном тесте использован именно аргумент `--no-prefill-borrow`** без дополнительной установки переменной.

### 8.2. Правильный конфиг и запуск 262K

Выполните подготовку кода, модели и исходного конфига по разделам 3–5.1. В текущем терминале задайте экспортируемые переменные `STRATA_ROOT`, `STRATA_DIR` из раздела 4.1 и активируйте то же виртуальное окружение Python. Не запускайте одновременно старый и новый сервер. Если работает исходный сервер из раздела 5.2, остановите его командой `systemctl --user stop strata-lowram.scope`; если работает другой эксперимент, остановите только соответствующий scope.

Создаём отдельную конфигурацию, исходный рабочий файл 35K не перезаписываем:

```bash
cd "$STRATA_ROOT"

python3 - <<'PY'
import os
import json
from pathlib import Path

d = Path(os.environ["STRATA_DIR"])
c = json.loads((d / "run-8gpu-lowram.json").read_text())
c["args"][c["args"].index("--max-context") + 1] = "262144"
if "--no-prefill-borrow" not in c["args"]:
    c["args"].append("--no-prefill-borrow")
c["log"] = str(d / "server-8gpu-no-mtp-262k-own.log")
p = d / "run-8gpu-no-mtp-262k-own.json"
p.write_text(json.dumps(c, indent=2) + "\n")
print(p)
PY

systemd-run --user --scope --unit=strata-own-262k \
    -p AllowedCPUs=0,1 \
    -p MemoryMax=4608M \
    -p MemorySwapMax=4G \
    -p MemoryHigh=infinity \
    python3 terminal/serve/server.py \
    --engine strata \
    --config "$STRATA_DIR/run-8gpu-no-mtp-262k-own.json" \
    --host 127.0.0.1 \
    --port 8100
```

Для публичной инструкции указан loopback вместо прослушивания всех интерфейсов, как в эксперименте. Для доступа из локальной сети самостоятельно настройте доверенный интерфейс и аутентификацию.

| Параметр | Подтверждённое значение |
|---|---|
| GPU | 0–7, layer split auto (до отключения заимствования границы 5, 10, 15, 20, 25, 30, 35) |
| Основная модель / PLE | Q8_0 / BF16 |
| `--max-context` | 262144 |
| `--kv` | fp16 |
| `--prefill` | 256 |
| `--spec` | 2 (lookup, без подключённого MTP) |
| `--no-prefill-borrow` | Включён |
| `--expert-cache` | auto |
| `--mmap-experts` | Включён |
| `--pool-workers` | 1 |
| `--vram-reserve-mib` / `--pcie-frac` | 384 / 0 |
| Stager ring / threads | 8 / 2 |
| Прогрев prefill / THP arena | `STRATA_PREFILL_WARM=0` / `STRATA_NO_ARENA_THP=1` |
| Тайм-аут готовности в JSON | 2400 с |
| AllowedCPUs | 0,1 |
| MemoryMax / MemorySwapMax / MemoryHigh | 4608M / 4G / infinity |

После `ready` проверьте фактический запуск:

```bash
grep -Ei 'engine started:|every expert is|prompt path|prompt buffers|draft layer loaded' \
    "$STRATA_DIR/server-8gpu-no-mtp-262k-own.log"
```

Ожидаемые строки из журнала успешного запуска:

```text
strata generate: every expert is in the GPU caches (10240 of 10240)
strata serve: layer split: 100% of the experts resident, the prompt path's streamed ring 96 slots
strata serve: the prompt path allocates its own buffers (too few cache slots to borrow)
```

В реальной командной строке движка присутствуют `--max-context 262144 --kv fp16 --prefill 256 --spec 2 --no-prefill-borrow`, отсутствует `--mtp`. Баннер «Drafting: MTP» не доказывает загрузку MTP; проверяйте строку запуска и строку `draft layer loaded`. Для этого режима должно отсутствовать сообщение о загрузке отдельного MTP-слоя. Вариант с MTP создаётся из данного рабочего JSON по разделу 9.2, не меняя исходник.

### 8.3. Итоговые измерения при окне 262K

Десять измерений, temperature=0, уникальные префиксы, без параллельных клиентов. Результаты окончательной рабочей конфигурации записаны 21 декабря 2026 г. Для точки 65 536 токенов приведён отдельный контрольный тест с генерацией 500 токенов; остальные точки получены при генерации 50 токенов. Рядом приведён контрольный запуск 262K с автоматическим заимствованием CUDA7 (50 выходных токенов). Обе серии без отдельного MTP.

| Промпт, токенов | PP с заимствованием | TG с заимствованием | PP собственные буферы | TG собственные буферы |
|---:|---:|---:|---:|---:|
| 256 | 50,1 | 53,4 | 143,9 | 47,3 |
| 512 | 89,8 | 38,1 | 263,7 | 49,7 |
| 1024 | 149,4 | 53,1 | 448,5 | 45,7 |
| 2048 | 229,8 | 43,1 | 675,2 | 48,3 |
| 4096 | 324,0 | 37,1 | 911,7 | 37,1 |
| 8192 | 387,8 | 43,5 | 1098,6 | 40,3 |
| 16384 | 445,8 | 47,1 | 1227,1 | 37,0 |
| 32768 | 458,3 | 37,4 | 1283,4 | 44,6 |
| 65536 | 479,0 | 35,2 | 1311,3 | 37,3 |
| 131072 | 529,2 | 36,4 | 1302,5 | 35,9 |

Единицы PP/TG — токенов/с. Разогрев 128 входных / 16 выходных токенов: PP 99,4, TG 39,7 в окончательной серии; в таблицу не включён.

В отдельном тесте 65 536 входных / 500 выходных токенов зафиксированы PP 1311,3 и TG 37,3 ток/с. Из 57 токенов lookup drafting принято 48 (84,2%). Отдельный MTP с собственными буферами позднее тоже проверен; результаты приведены в разделе 9.

### 8.4. Единый воспроизводимый тест для трёх вариантов и архивирование

После READY выполните в другом терминале (активируйте то же Python-окружение и задайте `STRATA_ROOT`, `STRATA_DIR` из раздела 4.1). Выберите `MODE=no-mtp` для сервера из раздела 8.2, `MODE=mtp3-q8` для сервера из раздела 9.2 или `MODE=mtp3-vision` для сервера из раздела 10.2. Последний использует порт 8090; остальные — 8100. Запускайте только один сервер и один тестовый клиент одновременно. Сами запросы выполняются строго последовательно. 

Ниже полностью исполняемый Bash-блок: создаёт архив, пишет локальный Python-скрипт, проверяет имя работающего scope, запоминает конфиг и параметры запуска, выполняет одинаковую методику для всех режимов. Длина окна сервера — 262144; серия включает промпты до 131072, разогрев 128/16. При `TEST=full` — 50 выходных токенов на основной точке, при `TEST=full-500` — 500 (именно такой вариант использован в серии со зрением). Для отдельного теста 65536/500 задайте `TEST=64k-500`. При сравнении Vision с чисто текстовым режимом не отправляйте изображения одновременно с серией; тестовые запросы содержат только текст. 

```bash
MODE=mtp3-vision            # или no-mtp, mtp3-q8
TEST=full-500               # или full, 64k-500

(
    set -e
    set -o pipefail
    case "$MODE" in
        no-mtp)
            CONFIG=run-8gpu-no-mtp-262k-own.json
            LOG=server-8gpu-no-mtp-262k-own.log
            UNIT=strata-own-262k
            PORT=8100
            ;;
        mtp3-q8)
            CONFIG=run-8gpu-mtp3-q8-262k-balanced.json
            LOG=server-8gpu-mtp3-q8-262k-balanced.log
            UNIT=strata-mtp3-balanced
            PORT=8100
            ;;
        mtp3-vision)
            CONFIG=run-8gpu-mtp3-vision-262k.json
            LOG=server-8gpu-mtp3-vision-262k.log
            UNIT=strata-vision-8090
            PORT=8090
            ;;
        *) echo "Unknown MODE: $MODE" >&2; exit 1 ;;
    esac
    systemctl --user is-active --quiet "$UNIT.scope"
    RUN="$STRATA_DIR/benchmarks/$(date +%Y%m%d-%H%M%S)_262k_${MODE}_${TEST}"
    mkdir -p "$RUN"
    cp "$STRATA_DIR/$CONFIG" "$RUN/"
    cp "$STRATA_ROOT/build-sm61/CMakeCache.txt" "$RUN/"
    if [ "$MODE" = mtp3-vision ]; then
        cp "$STRATA_ROOT/build-vision/CMakeCache.txt" "$RUN/CMakeCache-vision.txt"
        sha256sum "$STRATA_ROOT/build-vision/bin/strata-vision" > "$RUN/vision-sha256.txt"
    fi
    grep 'engine started:' "$STRATA_DIR/$LOG" > "$RUN/engine-command.txt"
    git -C "$STRATA_ROOT" diff --binary HEAD > "$RUN/source-changes.patch"

    {
        date -Is
        uname -a
        lscpu
        free -h
        nvidia-smi
        nvcc --version
        "$STRATA_ROOT/build-sm61/strata" --version
        git -C "$STRATA_ROOT" rev-parse HEAD
        git -C "$STRATA_ROOT" status --short
        git -C "$STRATA_ROOT/../sm_61-Strata-Special-Kernels" rev-parse HEAD
        sha256sum "$STRATA_ROOT/build-sm61/strata"
        systemctl --user show "$UNIT.scope" \
            -p AllowedCPUs -p EffectiveCPUs -p MemoryMax \
            -p MemoryHigh -p MemorySwapMax
        python3 -m pip freeze
    } > "$RUN/environment.txt"

    # Команда для воспроизведения с теми же параметрами.
    printf 'cd %q\n' "$STRATA_ROOT" > "$RUN/launch-command.txt"
    printf 'systemd-run --user --scope --unit=%q -p AllowedCPUs=0,1 -p MemoryMax=4608M -p MemorySwapMax=4G -p MemoryHigh=infinity python3 terminal/serve/server.py --engine strata --config %q --host 127.0.0.1 --port %q\n' \
        "$UNIT" "$STRATA_DIR/$CONFIG" "$PORT" >> "$RUN/launch-command.txt"

    cat > "$RUN/benchmark.py" <<'PYBENCH'
import json
import random
import sys
import uuid
import urllib.request

if len(sys.argv) != 3 or sys.argv[1] not in ("full", "full-500", "64k-500"):
    raise SystemExit("Usage: benchmark.py full|full-500|64k-500 PORT")
URL = "http://127.0.0.1:" + sys.argv[2]

def api(path, data=None):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
    )
    with urllib.request.urlopen(req, timeout=3600) as response:
        return json.load(response)

model = api("/v1/models")["data"][0]["id"]

def test(target, new_tokens):
    words = random.Random(target).choices(
        "engine system data memory network process control "
        "machine input output model speed device power "
        "signal monitor buffer layer compute test".split(),
        k=target
    )
    tag = uuid.uuid4().hex

    def body(n):
        return {
            "model": model,
            "messages": [{
                "role": "user",
                "content": tag + "\n" + " ".join(words[:n]) +
                    "\nWrite a detailed technical explanation of this list."
            }]
        }

    lo, hi = 0, target
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n = api("/v1/messages/count_tokens", body(mid))["input_tokens"]
        if n <= target:
            lo = mid
        else:
            hi = mid - 1

    data = body(lo)
    data.update(max_tokens=new_tokens, temperature=0)
    result = api("/v1/messages", data)
    t = api("/v1/status")["last_timings"]
    usage = result.get("usage", {})
    print(
        f'{target:6} | input {t.get("prompt_n", "?")} | '
        f'gen {t.get("predicted_n", "?")} | '
        f'PP {t["prompt_per_second"]:8.2f} | '
        f'TG {t["predicted_per_second"]:8.2f} | '
        f'cache {t.get("cache_n", "?")}',
        flush=True
    )
    with open("timings.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "target": target,
            "requested_output": new_tokens,
            "timings": t,
            "usage": usage
        }) + "\n")

if sys.argv[1] == "64k-500":
    test(65536, 500)
else:
    test(128, 16)
    for n in (256, 512, 1024, 2048, 4096, 8192,
              16384, 32768, 65536, 131072):
        test(n, 500 if sys.argv[1] == "full-500" else 50)
PYBENCH

    cd "$RUN"
    nvidia-smi > gpu-before-test.txt
    free -h > ram-before-test.txt
    result=0
    python3 -u benchmark.py "$TEST" "$PORT" 2>&1 | tee results.log || result=$?
    cp "$STRATA_DIR/$LOG" server.log
    nvidia-smi > gpu-after-test.txt
    free -h > ram-after-test.txt
    echo "Saved: $RUN"
    exit "$result"
)
```

Скрипт основан на фактически использованном тесте; в этой инструкции дополнительно сохраняет фактические счётчики входа/выхода, сырой JSON и поддерживает полную серию по 500 выходных токенов, отдельный режим 64K/500 и оба порта. Сверяйте `prompt_n`, `predicted_n`, `cache_n`, `draft_n`, `draft_n_accepted` и реальный журнал. Из-за уникального префикса повторное использование прежнего промпта не должно влиять на PP; ненулевой cache следует отметить в результатах. Архивирование не переписывает журналы или конфиги предыдущих серий.

Фактические локальные архивы:

- `benchmarks/20261221-123548_262k_no-mtp_spec2_own/` — итоговая серия без MTP.
- `benchmarks/20261221-124840_64k_gen500/` — отдельное измерение без MTP 65536/500.
- `benchmarks/20261221-222618_262k_mtp3_q8_balanced/` — итоговая серия MTP=3 Q8_0 без зрения.
- `benchmarks/20261221-231456_262k_mtp3_vision_gen500/` — итоговая серия MTP=3 Q8_0 со зрением, 500 выходных токенов на каждой основной точке.
 
Содержимое архивов не включено в этот публичный README. Не публикуйте без проверки сырые журналы, конфиги, версии пакетов, локальные пути, patch и системные сведения: исключите частные адреса, имена пользователей и секреты. Приведённый блок архивирования является переносимым эквивалентом отдельных реально выполненных команд; сам этот объединённый блок не запускался на тестовой машине.

### 8.5. Энергопотребление: 65 536 входных и 500 выходных токенов

Измерение проведено на том же работающем сервере: окно 262 144, Q8_0 + PLE BF16, KV FP16, 8 активных P104-100, без MTP, собственные буферы prefill. В компьютере физически установлены 12 карт P104-100, из них 8 задействованы в расчёте. Измеренная мощность относится ко **всей системе без монитора**, включая четыре незадействованные карты; мощность отдельных GPU или только активных карт не выделялась.

| Показатель | Prefill | Decode |
|---|---:|---:|
| Токенов | 65 536 | 500 |
| Скорость, ток/с | 1311,3 | 37,3 |
| Мощность всей системы, Вт | 765 | 500 |
| Время этапа, с | 49,9787 | 13,4169 |
| Энергия, Вт·ч | 10,62 | 1,86 |
| Энергия на токен, Дж | 0,583 | 13,42 |

Расчёт энергии: мощность этапа × время этапа / 3600. Нормирование на миллион токенов выполнено отдельно для входных и выходных токенов.

**Весь запрос: 12,48 Вт·ч за 63,4 секунды.**

В пересчёте на миллион токенов:

- Prefill — **0,162 кВт·ч**.
- Decode — **3,727 кВт·ч**.

Расчёт предполагает постоянство измеренной мощности на протяжении соответствующего этапа. Это расход системы при обслуживании запроса, без учёта первоначальной загрузки модели или простоя. Локальный архив измерения: `benchmarks/20261221-124840_64k_gen500/` (включает сырые тайминги и конфиг).

## 9. Подтверждённый запуск 262K с MTP=3 Q8_0

### 9.1. Почему для MTP потребовалось изменить разделение слоёв

Сначала из рабочего режима 262K без MTP (раздел 8.2) создан вариант с `--mtp` на Q8_0-пакет, `--spec 3`, сохранённым `--no-prefill-borrow` и автоматическим layer split. Сервер загрузился, но CUDA7 не вместила все эксперты последних пяти слоёв. Движок сообщил 1436 МиБ VRAM для MTP в этом длинном окне. При auto split:

- CUDA0–CUDA6: по 1280 экспертов (3,98 ГиБ на GPU);
- CUDA7: **1052 из 1280** экспертов (3,27 ГиБ);
- всего 10 012 из 10 240 (97,77%); не разместилось 228 экспертов, приблизительно 0,71 ГиБ их весов;
- отдельные prefill-буферы были выделены, но это не устраняло нехватку VRAM для экспертов.

Основная модель имеет 40 слоёв × 256 экспертов. Перенос одного слоя с CUDA7 на CUDA6 меняет требование последней карты с 1280 на 1024 эксперта, то есть примерно на 0,80 ГиБ. На CUDA6 вмещается 1536 экспертов. Поэтому оставили все основные параметры и назначили границы слоёв вручную.

| GPU | Без MTP: auto (слои) | MTP=3: ручное разделение (слои) | Экспертов с MTP | Объём кеша экспертов |
|---|---|---|---:|---:|
| CUDA0 | 0–4 | 0–4 | 1280 | 3,98 ГиБ |
| CUDA1 | 5–9 | 5–9 | 1280 | 3,98 ГиБ |
| CUDA2 | 10–14 | 10–14 | 1280 | 3,98 ГиБ |
| CUDA3 | 15–19 | 15–19 | 1280 | 3,98 ГиБ |
| CUDA4 | 20–24 | 20–24 | 1280 | 3,98 ГиБ |
| CUDA5 | 25–29 | 25–29 | 1280 | 3,98 ГиБ |
| CUDA6 | 30–34 | 30–35 | 1536 | 4,78 ГиБ |
| CUDA7 | 35–39 | 36–39 | 1024 | 3,19 ГиБ |
| Всего | 40 слоёв | 40 слоёв | **10240** | ≈31,88 ГиБ |

Это объём только экспертных весов, не суммарное использование VRAM. Указанные границы — первые слои последующих GPU, не число слоёв для каждой карты. Результат после изменения проверен запуском и тестом, а не только расчётом.

### 9.2. Создание и запуск рабочей конфигурации

Выполните 3–4 (включая 4.5), 5.1 и создание JSON без MTP в 8.2. Если требуется только MTP, сервер без MTP запускать не обязательно: достаточно подготовить его JSON. Перед запуском остановите только предыдущий Strata-сервер. Например, если запущен вариант из 8.2, `systemctl --user stop strata-own-262k.scope`. Используйте те же экспортированные пути и Python-окружение.

```bash
cd "$STRATA_ROOT"

python3 - <<'PYCFG'
import os
import json
from pathlib import Path

d = Path(os.environ["STRATA_DIR"]).resolve()
c = json.loads((d / "run-8gpu-no-mtp-262k-own.json").read_text())
mtp = d / "mtp-rt-q8"

for name in ("experts.bin", "dense.bin", "experts.txt"):
    if not (mtp / name).is_file():
        raise FileNotFoundError(mtp / name)

args = c["args"]
assert args[args.index("--max-context") + 1] == "262144"
assert args[args.index("--kv") + 1] == "fp16"
assert args[args.index("--prefill") + 1] == "256"
assert "--no-prefill-borrow" in args
assert "--mtp" not in args and "--split-device" not in args
args[args.index("--spec") + 1] = "3"
args += ["--mtp", str(mtp)]

c["parallel"] = 1
c["drafting"] = "mtp"
c["qwen4_mtp"] = str(mtp)
c["qwen4_mtp_mode"] = "on"
c["qwen4_mtp_spec"] = 3

c["layer_split"] = "5,10,15,20,25,30,36"
args += ["--split-device", "1,2,3,4,5,6,7"]
c["log"] = str(d / "server-8gpu-mtp3-q8-262k-balanced.log")

p = d / "run-8gpu-mtp3-q8-262k-balanced.json"
p.write_text(json.dumps(c, indent=2) + "\n")
print(p)
PYCFG

systemd-run --user --scope --unit=strata-mtp3-balanced \
    -p AllowedCPUs=0,1 \
    -p MemoryMax=4608M \
    -p MemorySwapMax=4G \
    -p MemoryHigh=infinity \
    python3 terminal/serve/server.py \
    --engine strata \
    --config "$STRATA_DIR/run-8gpu-mtp3-q8-262k-balanced.json" \
    --host 127.0.0.1 \
    --port 8100
```

Как и для запуска без MTP, в публичном примере указан localhost. Не запускайте одновременно оба сервера. Для возврата к режиму без MTP остановите `strata-mtp3-balanced.scope` и запустите исходный конфиг из 8.2; не редактируйте его параметры.

Контроль после READY из второго терминала:

```bash
grep -Ei 'engine started:|draft layer loaded|layer split: CUDA|every expert is|prompt path|prompt buffers' \
    "$STRATA_DIR/server-8gpu-mtp3-q8-262k-balanced.log"

nvidia-smi
free -h
```

Подтверждённые строки журнала:

```text
strata mtp: draft layer loaded (native Q8_0/Q8_0), 1436 MiB of VRAM (experts 816, dense 61)
strata generate: layer split: CUDA6 runs layers 30-35, expert cache 1536 slots (4.78 GiB), 1536 of its 1536 profiled pairs; slot 0 verified
strata generate: layer split: CUDA7 runs layers 36-39, expert cache 1024 slots (3.19 GiB), 1024 of its 1024 profiled pairs; slot 0 verified
strata generate: every expert is in the GPU caches (10240 of 10240)
strata serve: layer split: 100% of the experts resident, the prompt path's streamed ring 96 slots
strata serve: the prompt path allocates its own buffers (too few cache slots to borrow)
```

Реальная строка "engine started" должна содержать `--max-context 262144 --kv fp16 --prefill 256 --spec 3 --no-prefill-borrow --mtp <каталог mtp-rt-q8>`, заданные 7 устройств `--split-device` и границы `--layer-split 5,10,15,20,25,30,36`. Проверяйте наличие реальной загрузки MTP и полный кеш, а не только общий баннер «Drafting: MTP».

| Параметр | Без отдельного MTP | С MTP Q8_0 |
|---|---|---|
| GPU | 0–7 | 0–7 |
| Контекст | 262144 | 262144 |
| KV | fp16 | fp16 |
| `--prefill` | 256 | 256 |
| `--no-prefill-borrow` | Да | Да |
| `--spec` | 2 (lookup) | 3 |
| `--mtp` | Отсутствует | Каталог mtp-rt-q8 |
| Разделение слоёв | auto, 5 на GPU | 5/5/5/5/5/5/6/4 |
| Сессия | `parallel: 1` | `parallel: 1` |
| Эксперты в VRAM | 10240/10240 | 10240/10240 |
| `--expert-cache` / `--mmap-experts` | auto / да | auto / да |
| `--pool-workers` | 1 | 1 |
| Резерв VRAM / PCIe fraction | 384 МиБ / 0 | 384 МиБ / 0 |
| Cgroup CPU / RAM / swap | 0,1 / 4608M / 4G | 0,1 / 4608M / 4G |
| Stager ring / threads | 8 / 2 | 8 / 2 |
| Прогрев, THP arena, MemoryHigh | 0, 1, infinity | 0, 1, infinity |

Оба теста проведены последовательно одним клиентом, параметр `parallel: 1` сохранён. Лог не предоставляет отдельного подтверждения числа серверных слотов. В двух конфигурациях этого раздела зрение отключено; все измерения текстовые. Следующий, отдельный вариант с `mmproj-BF16.gguf` и собранным `strata-vision` описан в разделе 10.

### 9.3. Итоговые результаты 262K: с MTP и без

Одинаковые модель, KV FP16, 8 GPU, контекстное окно, размер порции prefill 256, собственные буферы, последовательный клиент и тестовые промпты. PP (prefill) — скорость обработки входных токенов, TG (decode) — скорость генерации выходных токенов. 

| Промпт, токенов | PP без MTP | TG без MTP | PP MTP=3 Q8_0 | TG MTP=3 Q8_0 | Изменение TG |
|---:|---:|---:|---:|---:|---:|
| 256 | 143,9 | 47,3 | 140,1 | 51,0 | +7,8% |
| 512 | 263,7 | 49,7 | 257,0 | 55,1 | +10,9% |
| 1024 | 448,5 | 45,7 | 433,4 | 46,6 | +2,0% |
| 2048 | 675,2 | 48,3 | 646,1 | 52,4 | +8,5% |
| 4096 | 911,7 | 37,1 | 861,7 | 50,0 | +34,8% |
| 8192 | 1098,6 | 40,3 | 1026,4 | 48,2 | +19,6% |
| 16384 | 1227,1 | 37,0 | 1130,4 | 47,9 | +29,5% |
| 32768 | 1283,4 | 44,6 | 1185,3 | 39,2 | −12,1% |
| 65536 | 1311,3 | 37,3 | 1207,0 | 40,2 | +7,8% |
| 131072 | 1302,5 | 35,9 | 1216,2 | 48,5 | +35,1% |

Единицы PP/TG — токенов/с. Разогрев 128/16: без MTP 99,4/39,7, MTP=3 86,2/34,6. В таблицу разогрев не включён. Точка 65536 без MTP относится к отдельному измерению с генерацией 500 токенов; с MTP и все остальные точки — 50 токенов. Среднее арифметическое TG по десяти приведённым точкам: 42,32 ток/с без MTP и 47,91 ток/с с MTP (+13,2%). Это не средняя скорость одного длинного запроса и не взвешенная по числу токенов величина.

На 131072 токенах изменение PP составило −6,6%, TG +35,1%. На 32768 токенах TG с MTP оказался ниже (−12,1%). Результаты не следует называть универсальным ускорением MTP: при его подключении дополнительно изменено разделение слоёв, а серия состоит из отдельных прогонов, не из многократных повторов. Энергопотребление при MTP отдельно не измерялось; цифры раздела 8.5 относятся только к режиму без MTP.

### 9.4. Когда именно падает Prefill и что нельзя менять

Критическое различие — **не сам размер окна 262K и не обязательно MTP**, а возможность движка заимствовать кеш экспертов для буферов обработки промпта. Сравним реально испытанные режимы. Во всех строках таблицы основная модель Q8_0 + PLE BF16, KV FP16, 8 GPU, `--prefill 256`.

| Максимальное окно | MTP / spec | `--no-prefill-borrow` | Разделение | PP 4096 | PP 16384 | PP 65536 | PP 131072 |
|---:|---|---|---|---:|---:|---:|---:|
| 35000 | Нет / 2 | Нет (auto) | auto | 902,1 | 1223,9 | — | — |
| 262144 | Нет / 2 | Нет (auto) | auto | 324,0 | 445,8 | 479,0 | 529,2 |
| 262144 | Нет / 2 | Да | auto | 911,7 | 1227,1 | 1311,3 | 1302,5 |
| 35000 | Q8_0 / 3 | Нет (auto) | auto | 330,4 | 458,5 | — | — |
| 262144 | Q8_0 / 3 | Нет (auto) | auto | 215,5 | 278,6 | 327,4 | 353,6 |
| 262144 | Q8_0 / 3 | Да | 5/5/5/5/5/5/6/4 | 861,7 | 1130,4 | 1207,0 | 1216,2 |

Без MTP при 262K сравнение с/без флага является проверкой одного изменения: остальные реальные аргументы совпадали. CUDA7 при отсутствии флага заняла под prefill 131 слот кеша. Добавление `--no-prefill-borrow` повысило PP на 128K в 2,46 раза, не меняя fp16 KV или размер порции. Поэтому для воспроизведения 262K **не удалять `--no-prefill-borrow`**. При 35K без MTP автоматическое решение изначально сохраняло свои буферы, и PP уже был высоким. Автоматический режим сам по себе не всегда вызывает падение; оно появляется, когда он реально начинает заимствовать слоты.

В старом запуске MTP без данного флага PP был существенно ниже. В окончательной конфигурации с MTP исправлены одновременно два фактора: заимствование буферов и недостаточная ёмкость последней карты. На 128K PP вырос с 353,6 до 1216,2 ток/с (3,44×). Эта пара замеров не разделяет вклад каждого изменения. В промежуточном режиме, где флаг был добавлен, но оставлено auto split, журнал подтвердил только 98% резидентности; скорость этого промежуточного режима не измерялась.

**Проверка условий быстрого Prefill перед любым новым замером:**

1. Убедиться, что в фактической строке запуска есть `--no-prefill-borrow`, `--prefill 256`, `--kv fp16`, нужный `--max-context`; в режиме MTP проверить также `--spec 3` и `--mtp`.
2. В журнале нужна полная резидентность `every expert is in the GPU caches (10240 of 10240)` и собственные буферы `the prompt path allocates its own buffers`. Строка `prompt path borrows ... slots` означает, что режим отличается от проверенного быстрого. Сообщение о 100% резидентности только на этапе decode не гарантирует, что слоты не будут заимствованы на prefill.
3. При MTP сохранять ручное разделение 5/5/5/5/5/5/6/4 на данном ПК. Если часть экспертов не помещается, сначала проверить свободную VRAM и размещение слоёв, не снижать контекст или KV автоматически.
4. На системе с 8 ГБ RAM сохранять ограничения CPU и RAM, `--mmap-experts`, малые буферы stager и `--prefill 256`. Это отдельная группа защит от RAM/OOM. Первые попытки с `--prefill 4096` вызывали сильное давление на память; увеличение chunk ради скорости на этой машине не проверено как рабочая оптимизация.
5. Если нужен другой формат KV, размер prefill, другой MTP, число карт или памяти, менять по одному параметру и сравнивать фактическую скорость, резидентность и тайминги. Результаты этой инструкции не гарантируют такие же скорости при другой конфигурации.

Параметр `STRATA_SPLIT_OWN=1` найден в коде, но вместо него в проверенных финальных запусках используется `--no-prefill-borrow`. Не требуется добавлять непроверенные переменные окружения, повышать `--prefill` или отключать guard Linux для получения указанных скоростей.

## 10. Подтверждённое подключение зрения (Vision BF16), 8 GPU, порт 8090

### 10.1. Сборка отдельного визуального энкодера

На той же рабочей ревизии Strata с тремя SM61-патчами и нашей правкой DotG собран отдельный CPU-энкодер, без обновления драйвера, замены основного движка или повторной подготовки trunk. Требуется уже имеющийся `$MODEL_DIR/mmproj-BF16.gguf` (около 861 МиБ), совместимый именно с используемыми весами Qwen4. За основу взята схема из JSON автора порта (`sm61/run/qwen4-35b-sm61.json`).

Активируйте Python-окружение, экспортируйте `STRATA_ROOT`, `MODEL_DIR`, `STRATA_DIR` по разделу 4.1. Не запускайте сборку нового компонента и обслуживание тяжёлых запросов одновременно на ПК с 8 ГБ RAM; остановите предыдущий Strata-сервер, если он ещё работает.

```bash
cd "$STRATA_ROOT"

# Если и только если запущен вариант с MTP без зрения из раздела 9.2.
if systemctl --user is-active --quiet strata-mtp3-balanced.scope; then
    systemctl --user stop strata-mtp3-balanced.scope
fi

test -r "$MODEL_DIR/mmproj-BF16.gguf"

cmake -S terminal/tools/vision \
    -B build-vision -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=OFF

cmake --build build-vision --target strata-vision -j 2
test -x build-vision/bin/strata-vision
```

Подтверждённый результат: CMake настроился, Ninja завершил `[17/17] Linking CXX executable bin/strata-vision`. Опция `STRATA_PORTABLE=OFF` оптимизирует бинарник под локальный процессор: не следует копировать этот бинарник на машину с иным CPU без пересборки. Визуальный энкодер считается отдельным компонентом — основную сборку `build-sm61/strata` не меняли.

### 10.2. Конфигурация и запуск с Vision

Берём подтверждённый JSON `run-8gpu-mtp3-q8-262k-balanced.json` из раздела 9.2. Не меняем модель, диапазон GPU, ручные границы split, MTP=3, KV FP16, 262K, prefill 256, собственные буферы и бюджет системной RAM. Создаём новый конфиг и отдельный лог. В отличие от текстового режима порт — 8090.

```bash
cd "$STRATA_ROOT"

python3 - <<'PYVISION'
import json
import os
from pathlib import Path

d = Path(os.environ["STRATA_DIR"]).resolve()
root = Path(os.environ["STRATA_ROOT"]).resolve()
model = Path(os.environ["MODEL_DIR"]).resolve()

c = json.loads((d / "run-8gpu-mtp3-q8-262k-balanced.json").read_text())
c["vision"] = {
    "exe": str(root / "build-vision/bin/strata-vision"),
    "mmproj": str(model / "mmproj-BF16.gguf"),
    "model": str(d / "trunk40-Q8_0.gguf"),
    "gpu": False,
    "max_tokens": 768,
    "threads": 2,
    "elastic": True
}
for key in ("exe", "mmproj", "model"):
    assert Path(c["vision"][key]).is_file(), c["vision"][key]

c["parallel"] = 1
c["port"] = 8090
c["log"] = str(d / "server-8gpu-mtp3-vision-262k.log")

p = d / "run-8gpu-mtp3-vision-262k.json"
p.write_text(json.dumps(c, indent=2) + "\n")
print(p)
PYVISION

systemd-run --user --scope --unit=strata-vision-8090 \
    -p AllowedCPUs=0,1 \
    -p MemoryMax=4608M \
    -p MemorySwapMax=4G \
    -p MemoryHigh=infinity \
    python3 terminal/serve/server.py \
    --engine strata \
    --config "$STRATA_DIR/run-8gpu-mtp3-vision-262k.json" \
    --host 127.0.0.1 \
    --port 8090
```

В реальном эксперименте слушали все интерфейсы, в публичной инструкции указан безопасный localhost. Веб-интерфейс: http://127.0.0.1:8090/; API: http://127.0.0.1:8090/v1. Не публикуйте сервер без аутентификации. Оба текстовых конфига и их прежний порт 8100 сохранены: на этом оборудовании не запускайте два сервера одновременно, даже на разных портах.

| Параметр | Проверенное значение со зрением |
|---|---|
| GPU основной модели | 8 × P104-100, GPU0–7 |
| Основные веса | Q8_0 + PLE BF16 |
| MTP | Q8_0, `--spec 3` |
| Слои на GPU | 5/5/5/5/5/5/6/4 (границы 5,10,15,20,25,30,36) |
| Контекст / KV | 262144 / FP16 |
| Prefill | 256, `--no-prefill-borrow` |
| Эксперты | 10240 из 10240 в VRAM |
| CPU-пул экспертов | `--pool-workers 1` |
| Лимит пользовательских сессий в JSON | `parallel: 1` |
| Vision | mmproj-BF16.gguf, CPU (`gpu: false`) |
| Vision threads / max_tokens | 2 / 768 |
| Vision elastic | true, загрузка при первом изображении, выгрузка через 120 с бездействия |
| Port | 8090 |
| CPU cgroup | AllowedCPUs=0,1 |
| MemoryMax / MemorySwapMax / MemoryHigh | 4608M / 4G / infinity |
| Остальные настройки | Сохранены из раздела 9.2 |

Оболочка данной ревизии сама добавляет `--vision`, когда есть секция `vision` в JSON. В подтверждённом запуске это отражено в журнале, отдельный CLI-флаг вручную не потребовался. Предупреждение о невозможности освободить VRAM из кеша при layer split относится к механизму GPU-энкодера; в нашей конфигурации используется CPU-энкодер. Не уменьшали кеш экспертов ради зрения.

Контроль в соседнем терминале:

```bash
curl -s http://127.0.0.1:8090/health
grep -Ei 'engine started:|draft layer loaded|every expert is|prompt path|images:|vision' \
    "$STRATA_DIR/server-8gpu-mtp3-vision-262k.log"
nvidia-smi
free -h
```

В строке READY было `context 262144 tokens, images on`. Отправка первого изображения через веб-интерфейс вызвала запуск CPU-энкодера — фактически наблюдалось:

```text
[strata] images: the image encoder starts with the first picture and stops after 120 s without one
[strata] images: the image encoder started in 5.2 s, on the CPU
[strata] reading the prompt: 281 of 442 tokens, 2 s so far
[strata] reading the prompt: 441 of 442 tokens, 6 s so far
[strata] done: 1390 tokens in 34 s (51.0 tok/s) (stop, cancel=False)
```

Это подтверждает загрузку визуального энкодера, обработку запроса с изображением без аварии и завершение генерации; отдельно не проверена точность понимания картинки, поскольку содержание изображения и ответа в этом журнале отсутствует. 442 — общая длина входного промпта с изображением, не количество только визуальных токенов. 1390 — выходные токены с размышлением и ответом. Скорость 51,0 ток/с относится к decode; 34 с — время, отражённое журналом для запроса, отдельное время запуска энкодера 5,2 с не складывается с ним без уточнения границ измерения.

Проверено, что этот CPU-вариант запускается при прежнем ограничении памяти. GPU-энкодер SM61, работа на отдельной девятой карте и точный максимум RAM при больших изображениях пока не проверены.

Остановка именно этого сервера:

```bash
systemctl --user stop strata-vision-8090.scope
```

### 10.3. Тест 262K с Vision, генерация по 500 токенов

21 декабря выполнен полный **текстовый** тест при подключённом Vision (без передачи изображения в тестовых запросах), на той же основной модели и ручном распределении. Использована копия ранее сохранённого скрипта MTP: заменены только порт 8100 на 8090 и лимит 50 на 500 выходных токенов. Для повторения с нуля примените раздел 8.4, `MODE=mtp3-vision`, `TEST=full-500`. Для точного повторения на исходном ПК можно взять ранее сохранённый `benchmark.py`, заменить в копии адрес и `test(n, 50)` на `test(n, 500)`. Разогрев 128/16 оставлен прежним.

| Промпт, токенов | PP MTP без Vision (50 выходных) | TG MTP без Vision (50 выходных) | PP MTP с Vision (500 выходных) | TG MTP с Vision (500 выходных) |
|---:|---:|---:|---:|---:|
| 256 | 140,1 | 51,0 | 140,0 | 52,0 |
| 512 | 257,0 | 55,1 | 251,4 | 49,0 |
| 1024 | 433,4 | 46,6 | 427,3 | 48,7 |
| 2048 | 646,1 | 52,4 | 645,4 | 45,7 |
| 4096 | 861,7 | 50,0 | 851,9 | 47,6 |
| 8192 | 1026,4 | 48,2 | 1016,8 | 46,0 |
| 16384 | 1130,4 | 47,9 | 1127,3 | 47,5 |
| 32768 | 1185,3 | 39,2 | 1182,8 | 47,7 |
| 65536 | 1207,0 | 40,2 | 1204,8 | 44,7 |
| 131072 | 1216,2 | 48,5 | **1214,4** | **43,5** |

Все скорости в токенах/с. Разогрев 128/16 со зрением: PP 91,4, TG 48,8. Среднее арифметическое TG по десяти основным точкам со зрением — 47,24 ток/с; без зрения, при 50 выходных — 47,91. Разница PP на 128K составляет всего −0,15%. Таким образом, при подключённом Vision высокая скорость обработки **текста** сохранилась. Сравнение TG не является строгим A/B на влияние Vision, так как длина генерации различается; в серии со зрением использован в десять раз более длинный лимит генерации. Для доказательства влияния Vision отдельно нужны одинаковые по 500 выходных токенов тесты с ним и без него. Само кодирование изображений в эту таблицу не входит.

Фактический архив: `benchmarks/20261221-231456_262k_mtp3_vision_gen500/`. В нём сохранены копия скрипта, конфигурация, CMakeCache основного и визуального компонентов, git commit, изменения исходников, SHA-256 бинарников, команда движка, настройки cgroup, результаты и серверный лог, состояние GPU и RAM. Не публикуйте необработанные локальные журналы автоматически.

### 10.4. Занятость VRAM и перспектива семи карт

Во время текстового теста с подключённым Vision интерфейс показал суммарно 50,5 GB VRAM из 64 GB номинальных, 10240 экспертов / 31,9 GB и системную RAM 4,5/8 GB. По GPU наблюдалось (единицы как отображены в интерфейсе, округлены):

| GPU | Занято, GB |
|---|---:|
| 0 | 6,0 |
| 1 | 5,9 |
| 2 | 5,9 |
| 3 | 6,5 |
| 4 | 5,9 |
| 5 | 5,9 |
| 6 | 7,3 |
| 7 | 7,0 |
| Сумма по округлённым значениям | 50,4 |

Расхождение с 50,5 объясняется округлением показаний интерфейса. Это снимок состояния во время теста, не максимум за всё время работы. Интерфейс показывал 49°C максимальной температуры и около 531 Вт в поле мощности GPU; это не измерение всей системы от розетки. Отдельных энергетических измерений режима Vision не проводилось.

**Предварительный расчёт, не результаты новых запусков.** Если трактовать отображённые 50,5 GB как ГиБ, при доступных 7,93 ГиБ на карту получаем:

| GPU | Доступно, ГиБ | Остаток относительно 50,5 ГиБ |
|---:|---:|---:|
| 8 | 63,44 | +12,94 |
| 7 | 55,51 | +5,01 |
| 6 | 47,58 | −2,92 |

Семь карт по суммарному объёму выглядят перспективными. Возможное первое распределение — 6/6/6/6/6/6/4 слоёв, чтобы оставить четыре слоя на последней карте. Нужно фактически проверить число резидентных экспертов на каждой карте и отсутствие заимствования буферов Prefill; отдельные GPU могут не вместить свою долю, даже если общий объём достаточен. Шесть карт с текущим окном и MTP по измеренной сумме выглядят менее перспективными; сокращение числа GPU может уменьшить часть накладных выделений, но его величина не измерена. Конфигурации на 7 и 6 GPU **с этими настройками и зрением ещё не испытаны**. Не считать расчёт готовым результатом.

## 11. Итог

На проверенной Linux-системе с 8 ГБ RAM и восемью P104-100 успешно собрана Strata 0.1.73 под SM 6.1 с NVCC 12.0. Подготовлена Qwen4-35B-A3B Q8_0 с PLE BF16; во всех окончательных запусках 10 240 экспертов в VRAM.

- **Без отдельного MTP, окно 262144, FP16 KV:** PP до 1311,3 ток/с, TG в среднем по представленным точкам 42,32 ток/с.
- **С MTP=3 Q8_0 при том же окне:** PP до 1216,2 ток/с, TG в среднем по представленным точкам 47,91 ток/с; на 128K PP 1216,2, TG 48,5 ток/с.
- **С MTP=3 Q8_0 и Vision BF16 на CPU, порт 8090:** текстовый тест с генерацией 500 токенов на каждой точке: PP до 1214,4 ток/с, TG в среднем 47,24 ток/с. Отдельный запрос с изображением прошёл успешно: запуск CPU-энкодера 5,2 с, 442 входных и 1390 выходных токенов, TG 51,0 ток/с.
- Для всех трёх режимов критичен `--no-prefill-borrow`, для MTP дополнительно подтверждено ручное разделение слоёв 5/5/5/5/5/5/6/4.
- Расход энергии измерен без MTP: 12,48 Вт·ч за 63,4 с на 65536 входных и 500 выходных токенов; 0,162 кВт·ч/млн входных и 3,727 кВт·ч/млн выходных токенов.

Строгое заполнение окна 262144 не проверялось: максимальный фактически обработанный промпт в серии — 131072. Остаётся проверить качество вычислений и распознавания изображений, повторяемость тестов, точное число серверных слотов, энергию MTP/Vision, FP16/IQ4_NL MTP, GPU-энкодер и минимальную RAM. Следующий эксперимент — 7 карт при сохранении параметров 262K, FP16 KV, MTP=3 и Vision. Более восьми GPU данная версия ограничивает в исходном коде. Настройки и результаты являются подтверждёнными для проверенного ПК и указанных файлов модели, а не гарантией на любой другой системе.
