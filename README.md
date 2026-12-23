# ДЗ 3. Вызовы функций с Qwen3.5-0.8B

Корниенко Сергей · М05-602б

[Условия и данные](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools) · [Отчёт](report.md) · [Эксперименты](experiments.csv) · [Диагностика](diagnostics.json)

[Скачать итоговый адаптер](https://github.com/Neriston/llm-hw03/releases/latest/download/hw03_adapters.zip) из GitHub Releases. Распакуйте `hw03_adapters.zip` в корень проекта рядом с `predict.py`. Путь к весам для PEFT — `adapters/midpoint/`. Контрольные суммы приведены в [манифесте](results/adapter_sha256.json).

## Подготовка

Используйте Python 3.11 или 3.13. Проверка на T4 выполнена с Python 3.13.18 и PyTorch 2.14.1+cu130. Команды запускаются из корня проекта. В Colab выберите T4. На Apple Silicon для MLX используйте `requirements-mac.txt`.

```bash
python -m pip install -r requirements.txt
python get_data.py
python -m unittest -v
```

Скрипт `get_data.py` берёт три файла из закреплённого коммита курса и проверяет SHA-256. Данные основаны на [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0). В репозиторий данные и веса базовой модели не входят. При первом запуске Transformers загрузит [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Для уже скачанного снимка можно указать `QWEN_PATH`.

## Пересчёт без GPU

Для проверки сохранённых результатов достаточно стандартной библиотеки Python. После `python get_data.py` запустите `python check_submission.py`. Скрипт проверит 31 строку таблицы экспериментов, метрики, ID и формат обоих файлов ответов. После распаковки весов команда `python check_submission.py --weights` дополнительно проверит SHA-256 файлов релиза.

## Ответы для проверки

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/midpoint --input data/test_inputs.jsonl --output test_answers.jsonl
```

Путь можно заменить идентификатором адаптера на Hub. Модель генерирует до 160 токенов за проход без сэмплирования. Пустой список `[]` означает отказ, `null` — ошибку разбора. Продолжить прерванный запуск с теми же весами можно с флагом `--resume`.

По умолчанию PyTorch использует CUDA, а при её отсутствии — CPU. Тестовые ответы получены на Apple M4 с `--backend metal --batch-size 160`. MLX обрабатывает до 32 последовательностей одновременно. В обоих случаях загрузка идёт через `AutoModelForCausalLM` с объединением весов PEFT.

## Обучение и проверка

Первые четыре адаптера обучаются на одних и тех же 256 примерах в одинаковом порядке. В `full16_long` выборка увеличена до 768, в `signatures` используются все 5 000 строк train и краткие описания функций. Для продолжения обучения в `complement` нужны веса и `metrics.json` от `signatures`. Для проверки готового решения достаточно одного адаптера `midpoint` из релиза.

```bash
python predict.py --adapter none --input data/dev.jsonl --output runs/base.jsonl
python predict.py --adapter none --shots 3 --input data/dev.jsonl --output runs/shots3.jsonl
for v in attn8 attn16 full16 dora16; do
  python train.py --variant "$v" --samples 256 --out "adapters/$v"
done
python train.py --variant full16 --samples 768 --out adapters/full16_long
python train.py --variant full16 --compact --samples 5000 --layers 12 --lr 0.00018 --out adapters/signatures
for v in attn8 attn16 full16 dora16 full16_long; do
  python predict.py --adapter "adapters/$v" --style json --input data/dev.jsonl --output "runs/$v.jsonl"
done
python predict.py --adapter adapters/full16_long --style json --hints --input data/dev.jsonl --output runs/full16_long_hints.jsonl
python predict.py --adapter adapters/signatures --style typed --no-hints --input data/dev.jsonl --output runs/signatures.jsonl
python predict.py --adapter adapters/signatures --style typed --hints --input data/dev.jsonl --output runs/signatures_hints.jsonl
python predict.py --adapter adapters/signatures --refine --input data/dev.jsonl --output runs/signatures_refine.jsonl
python train.py --continue-from adapters/signatures --lr 0.00009 --out adapters/complement
python predict.py --adapter adapters/complement --no-hints --input data/dev.jsonl --output runs/complement.jsonl
python predict.py --adapter adapters/complement --refine --input data/dev.jsonl --output runs/complement_refine.jsonl
for v in signatures complement; do
  for mode in focus narrow; do
    python probe.py --adapter "adapters/$v" --first "runs/$v.jsonl" --mode "$mode" --output "runs/${v}_$mode.jsonl"
  done
done
python check_calls.py
python train.py --variant full16 --samples 256 --out adapters/qlora16_t4 --nf4
python train.py --variant full16 --samples 256 --out adapters/full16_t4
for m in qlora16_t4 full16_t4; do
  python predict.py --adapter "adapters/$m" --style json --input data/dev.jsonl --output "runs/$m.jsonl" --batch-size 16
done
python midpoint.py
python longcalls.py --adapter adapters/complement --no-options --input data/dev.jsonl --output runs/complement_longcalls.jsonl
python predict.py --adapter adapters/midpoint --no-hints --input data/dev.jsonl --output runs/midpoint_raw.jsonl
python predict.py --adapter adapters/midpoint --hints --input data/dev.jsonl --output runs/midpoint_hints.jsonl
python predict.py --adapter adapters/midpoint --no-options --input data/dev.jsonl --output runs/midpoint_checked.jsonl
python longcalls.py --adapter adapters/midpoint --no-options --input data/dev.jsonl --output runs/midpoint_longcalls.jsonl
python predict.py --adapter adapters/midpoint --input data/dev.jsonl --output runs/midpoint_options.jsonl
python evaluate.py
best=$(cat runs/best.txt)
python score.py --pred "runs/$best.jsonl" --ref data/dev.jsonl --errors runs/errors.jsonl
python evaluate.py --test
```

В режиме `--style json` модель видит полные описания функций. В `--style typed` остаются название, аргументы с типами и описание самой функции. Базовая модель по умолчанию получает JSON без примеров.

Скрипт `midpoint.py` усредняет матрицы LoRA двух этапов. При генерации итоговый адаптер сначала выбирает функции, затем уточняет аргументы с примерами из `data/train.jsonl`. Когда в описании есть допустимые значения или в запросе упомянуты настройки по умолчанию, возможен третий проход. Алгоритм выбирает один из полных ответов. Лимит в отдельном эксперименте `longcalls.py` составляет 320 токенов.

| Режим | Как запустить |
|---|---|
| Без примеров | `--no-hints` |
| Только запрос с примерами | `--hints` |
| Два прохода с проверкой функций | `--refine` |
| Предыдущий режим с проверкой аргументов | `--refine --grounded` либо `--no-options` для адаптера |
| Проверка допустимых значений и дополнительный запрос | Стандартная команда для адаптера |
| Второй проход только с выбранными функциями | `--focus narrow` |
| С пояснениями к параметрам выбранных функций | `--focus focus` |

К любому варианту `--focus` можно добавить `--grounded`. Для сравнения без повторного первого прохода `probe.py` берёт его ответы из указанного файла dev. Скрипт `check_calls.py` сравнивает целые ответы с первого и второго проходов и сохраняет варианты с суффиксом `_checked`. Скрипт передаёт в функцию выбора лишь запрос и инструменты. Записи `answers` используются только для оценки.

`evaluate.py` выбирает лучший адаптер по точному совпадению на dev. При равной точности приоритет у меньшего числа обучаемых параметров. Флаг `--test` проверяет идентификаторы и разбор JSON, эталонных ответов теста нет. Память CPU в таблице измерена по пиковому RSS процесса в ГиБ. На CUDA записывается пик выделенной памяти PyTorch. Для базовых прогонов поле памяти обучения пустое. Из-за различий аппаратуры, порядка операций и округления после повторного обучения результаты могут отличаться.

Если на T4 не хватает памяти, добавьте к командам обучения `--batch-size 2 --accum 4`. Эффективный размер пакета останется равным восьми. Порядок примеров внутри шагов изменится.

## Квантизация на T4

Оба запуска с суффиксом `_t4` выполнены в Colab с Python 3.13, PyTorch 2.14.1+cu130 и bitsandbytes 0.51.0. Для `--nf4` нужна CUDA. Перед созданием LoRA фиксируется одинаковый seed. Квантизация применяется только при обучении. Оба адаптера оцениваются на исходной Qwen. Время включает компиляцию ядер.

## Повторяемость

Скрипт повторяет генерацию на 24 тестовых задачах (seed 2026) и сравнивает нормализованные вызовы с сохранёнными.

```bash
python reproduce.py --adapter adapters/midpoint --file test_answers.jsonl --output runs/replay_midpoint.jsonl
```

Ответы на dev лежат в [results](results/). Чтобы проверить метрику итогового адаптера без запуска модели, выполните `python score.py --pred results/midpoint_options.jsonl --ref data/dev.jsonl`.

Отдельный прогон на T4 использует 64 других задания (seed 23122026, пакет 16). Первая команда сверяет сохранённый повтор, вторая заново запускает генерацию.

```bash
python reproduce.py --fresh --compare-only --adapter adapters/midpoint --file test_answers.jsonl --output results/t4_midpoint.jsonl
python reproduce.py --fresh --adapter adapters/midpoint --file test_answers.jsonl --output runs/t4_midpoint.jsonl
```
