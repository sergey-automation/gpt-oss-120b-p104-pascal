# Strata SM 6.1 на NVIDIA P104-100: сборка, настройка и проверка

**Практический отчёт и инструкция воспроизведения, 20–21 декабря 2026 года.**

Успешная конфигурация: **8 × NVIDIA P104-100 8 ГиБ, Qwen4-35B-A3B Q8_0 + PLE BF16, KV FP16, контекстное окно до 262 144 токенов, всего 8 ГБ оперативной памяти ПК.** Первоначальный тест с окном 35 000 токенов описан в разделах 5–7. Позднее протестирован запуск с окном 262 144 токена и промптами до 131 072 токенов. Для длинного окна критически важен параметр `--no-prefill-borrow` (раздел 8): он восстановил скорость prefill до 1311,3 ток/с без уменьшения контекста и изменения квантования KV.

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
| `mmproj-BF16.gguf` | Имелся, но в текстовом эксперименте Strata не использовался |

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

Инструмент отделяет рабочие 40 слоёв от дополнительного MTP-блока и преобразует объединённые представления некоторых тензоров в структуру, ожидаемую Strata. Исходная квантовка Q8_0 основных весов сохраняется. MTP-слой в этой конфигурации не используется.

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

## 5. Успешная исходная настройка для 8 ГБ RAM и восьми P104-100 (окно 35K)

Главное отличие от первых неудачных запусков — ограниченная глубина буферов RAM для передачи экспертов в GPU, меньше CPU-потоков, небольшая порция prefill и отсутствие мягкого cgroup-лимита, который вызывал непрерывное освобождение памяти.

| Параметр | Рабочее значение |
|---|---|
| GPU / разделение | 0–7 / auto, по пять слоёв на каждую карту в измеренном запуске |
| Контекстное окно | 35000 |
| KV cache | FP16 |
| Prefill | 256 |
| Эксперты | `--mmap-experts`, `--expert-cache auto` |
| `--pool-workers` | 1 |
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

Испытание 21 декабря 2026 года на той же сборке Strata 0.1.73, восьми P104-100 и Qwen4-35B-A3B Q8_0 + PLE BF16. Окно — 262 144 токена (256 Ki-токенов), максимальный **фактически проверенный промпт** — 131 072 токена. Заполнение всего окна 262 144 токена не тестировалось.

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

В реальной командной строке движка присутствуют `--max-context 262144 --kv fp16 --prefill 256 --spec 2 --no-prefill-borrow`, отсутствует `--mtp`. Баннер «Drafting: MTP» не доказывает загрузку MTP; проверяйте строку запуска и строку `draft layer loaded`.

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

В отдельном тесте 65 536 входных / 500 выходных токенов зафиксированы PP 1311,3 и TG 37,3 ток/с. Из 57 токенов lookup drafting принято 48 (84,2%). MTP с отключённым заимствованием пока не проверен.

### 8.4. Повторение серии и архивирование

Используйте тестовый скрипт из раздела 7, сохранив набор слов, температуру, разогрев и 50 выходных токенов. Для окна 262K замените заключительный цикл на следующий (точка 65536 в итоговой таблице соответствует отдельному измерению с 500 выходными токенами):

```python
for n in (256, 512, 1024, 2048, 4096, 8192,
          16384, 32768, 65536, 131072):
    test(n, 500 if n == 65536 else 50)
```

Сохраните Python-код в `benchmark.py`, выполните после READY во втором терминале один раз. Для каждого эксперимента создавайте отдельную папку. Ниже пример архивирования; `benchmark.py` должен лежать в текущем каталоге до запуска команды.

```bash
RUN="$STRATA_DIR/benchmarks/$(date +%Y%m%d-%H%M%S)_262k_no-mtp_spec2_own"
mkdir -p "$RUN"
cp benchmark.py "$RUN/"
cp "$STRATA_DIR/run-8gpu-no-mtp-262k-own.json" "$RUN/"
cp "$STRATA_ROOT/build-sm61/CMakeCache.txt" "$RUN/"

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
    sha256sum "$STRATA_ROOT/build-sm61/strata"
    systemctl --user show strata-own-262k.scope \
        -p AllowedCPUs -p EffectiveCPUs -p MemoryMax \
        -p MemoryHigh -p MemorySwapMax
} > "$RUN/environment.txt"

git -C "$STRATA_ROOT" diff --binary HEAD > "$RUN/source-changes.patch"

grep 'engine started:' "$STRATA_DIR/server-8gpu-no-mtp-262k-own.log" \
    > "$RUN/engine-command.txt"

# Сохраните также shell-команду из раздела 8.2 в launch-command.txt.
(
    cd "$RUN"
    set -o pipefail
    python3 -u benchmark.py 2>&1 | tee results.log
)
cp "$STRATA_DIR/server-8gpu-no-mtp-262k-own.log" "$RUN/server.log"
nvidia-smi > "$RUN/gpu-after-test.txt"
free -h > "$RUN/ram-after-test.txt"
```

В фактическом эксперименте создан архив `benchmarks/20261221-123548_262k_no-mtp_spec2_own/`: конфиг запуска, shell-команда запуска, версия и параметры окружения, CMakeCache, изменения исходников, скрипт, журнал сервера, таблица скоростей и сырые данные `timings.jsonl`, а также состояние GPU и RAM после теста. Архив входит в локальные результаты владельца оборудования; его файлы не включены в этот публичный README. Не публикуйте без проверки сырые журналы и конфигурации, если там содержатся локальные адреса, имена пользователей либо секреты.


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

## 9. Итог

На проверенной Linux-системе с 8 ГБ RAM и восемью P104-100 удалось собрать Strata 0.1.73 под SM 6.1 старым NVCC 12.0, подготовить имеющуюся Qwen4-35B-A3B Q8_0 с PLE BF16, полностью разместить экспертов в VRAM и запустить контекстное окно 262 144 токена (KV FP16). При `--no-prefill-borrow` достигнута скорость prefill 1311,3 ток/с на 65 536 токенах (TG 37,3 при генерации 500 токенов) и 1302,5 ток/с на 131 072 токенах, TG на 131 072 — 35,9 ток/с. Исходный режим 35K достигал PP 1285 и TG до 51,5 ток/с. Это результаты отдельных прогонов, не усреднённые показатели.

Критически важны: совместимая ревизия исходников, локальная правка DotG для CUDA 12.0, native pack без RAM-копии всех экспертов, маленький размер prefill и буферов stager, ограниченный CPU-пул и cgroup-защита системы. Для окна 262K важно отключить заимствование экспертов для буферов prefill (`--no-prefill-borrow`), сохранив полную резидентность экспертов.

Остаётся проверить качество вычислений относительно исходного движка, воспроизводимость на других комплектах весов, повторяемость тестов, заполнение полного окна 262 144 токена, MTP с собственными буферами prefill и минимально необходимый объём RAM. Более восьми GPU для данной ревизии не подтверждены.
