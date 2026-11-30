# Сегментация птиц

U-Net с энкодером ResNet-18 выделяет силуэт птицы. Средний IoU на 1 406 изображениях val составил **0,90167**. На 128 кадрах Apple M4 Pro батч из восьми сократил среднее время получения маски с 6,725 до 3,524 мс на изображение (ускорение 1,91×). Оба режима дали IoU 0,90208. [Отчёт и графики](report.md) · [Ответы](answers.md) · [Веса лучшей модели](https://github.com/vitalykab/HW4_kabanovvitaliy/releases/download/v1.0/bird-unet.pt) · [Конфигурация](configs/exp03_finetune.yaml)

### Запуск

Для обучения и оценки распакуйте [архив курса](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view) в корень проекта. В нём появятся каталоги `data/train/{images,gt}` и `data/val/{images,gt}`. Для предсказания достаточно папки с фотографиями и весов из релиза. Замените `path/to/images` на путь к этой папке.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p weights
test -s weights/bird-unet.pt || curl -fL https://github.com/vitalykab/HW4_kabanovvitaliy/releases/download/v1.0/bird-unet.pt -o weights/bird-unet.pt
python evaluate.py --weights weights/bird-unet.pt --images data/val/images --masks data/val/gt
python inference.py --weights weights/bird-unet.pt --images path/to/images --output predictions
```

Обучение с начала и повтор замера на Apple M4 Pro

```sh
export OMP_NUM_THREADS=4
for cfg in exp01_baseline exp02_augment exp03_finetune; do
  python train.py --config "configs/$cfg.yaml" --data-root data --runs-dir runs
done
python benchmark.py --weights weights/bird-unet.pt --images data/val/images --masks data/val/gt --device mps --batch-size 8 --limit 128 --repeats 5
```
