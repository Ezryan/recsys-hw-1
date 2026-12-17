# Данные Дзена

**Студент:** Шуминов Эзра Самирович  
**Группа:** Б05-305д

Источник — [архив Дзена из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1), около 763 МБ. `user_ratings.gz` содержит словари оценок `trainRatings` и `testRatings`, `item_meta.gz` — метаданные публикаций.

SHA-256 архива: `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

## Подготовка и запуск

Из корня репозитория:

```bash
cd hw2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace experiments.ipynb --ExecutePreprocessor.timeout=-1
```

Первая ячейка скачивает архив, если его нет в `.local/data/`, и извлекает два файла. Для ручной подготовки создайте этот каталог и положите туда `zen_dataset.tar.gz` либо оба файла из архива без распаковки внутреннего gzip. Другой каталог задаётся через `DZEN_DATA_DIR`.

Для разметки текстовых пар ноутбук скачивает [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2) в `.local/hub/` и сохраняет эмбеддинги в `.local/cache/`. Все модели и оценки рассчитываются на CPU. Данные, окружение, веса и кеш находятся под правилами `.gitignore`.
