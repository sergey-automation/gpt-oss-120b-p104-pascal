# GPU speed diagnostic

The diagnostic does not modify GPU clocks, power limits or fan settings. Every GPU gets a separate pinned host buffer, device buffer and CUDA stream. It starts H2D on all GPUs concurrently, waits for the complete phase, starts D2H on all GPUs concurrently, and then runs compute on all GPUs concurrently. FP32 cuBLAS SGEMM is used for compute and fan-identification load.

## Benchmark only

```bash
cd /home/serg/workspace/versions/TurboPrefill_b10068/GPU_speed_diagnostic
python3 gpu_diagnostic.py
```

## Benchmark and load three slowest GPUs simultaneously for 60 seconds

```bash
python3 gpu_diagnostic.py --stress-slowest 3 --stress-seconds 60
```

## Benchmark and load three slowest GPUs one at a time for 60 seconds each

This mode is the easiest way to identify each physical card by its fans.

```bash
python3 gpu_diagnostic.py --stress-each-slowest 3 --stress-seconds 60
```

## Load explicit physical GPU indices after the benchmark

```bash
python3 gpu_diagnostic.py --stress-gpus 2,3,4,6 --stress-seconds 60
```

Reports are written under `GPU_speed_diagnostic/gpu_reports/YYYYMMDD_HHMMSS/`.
**Обычная проверка**
Положи папку `GPU_speed_diagnostic` в проект и запусти:

```bash
cd /home/serg/workspace/versions/TurboPrefill_b10068/GPU_speed_diagnostic

python3 gpu_diagnostic.py
```

При первом запуске скрипт автоматически соберёт `gpu_probe.cu` через `nvcc`, затем последовательно проверит все 15 GPU:

- скорость записи ОЗУ → GPU (`H2D`);
- скорость чтения GPU → ОЗУ (`D2H`);
- FP32 compute через `cuBLAS SGEMM`;
- стабильность результатов (`CV%`).

Текущий `CUDA_VISIBLE_DEVICES` не учитывается: без `--gpu-indices` проверяются все физические GPU.

**Поиск по вентиляторам**
Проверить все карты, выбрать пять самых медленных и затем нагружать их по одной, каждую ровно одну минуту:

```bash
cd /home/serg/workspace/versions/TurboPrefill_b10068/GPU_speed_diagnostic

python3 gpu_diagnostic.py \
  --stress-each-slowest 5 \
  --stress-seconds 60
```

Перед каждой минутой будет написано примерно:

```text
physical GPU 3, CUDA logical 3, PCI 00000000:09:00.0
```

В этот момент смотри, у какой физической карты раскручиваются вентиляторы. Через 60 секунд нагрузка выключится и начнётся следующая карта.

Чтобы одновременно нагрузить пять худших:

```bash
python3 gpu_diagnostic.py \
  --stress-slowest 5 \
  --stress-seconds 60
```

**Отчёт**
После запуска появится каталог вида:

```text
GPU_speed_diagnostic/gpu_reports/20260731_190000/
```

Посмотреть последний отчёт:

```bash
cd /home/serg/workspace/versions/TurboPrefill_b10068/GPU_speed_diagnostic

LATEST=$(find gpu_reports -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)

cat "$LATEST/report.md"
```

В таблице `Slow rank = 1` означает самую медленную карту. Также создаются:

```text
results.csv
results.json
raw_probe.log
stress_monitor.csv
```

Скрипт не меняет power limit, частоты или управление вентиляторами. Он только создаёт вычислительную нагрузку.
