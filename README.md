# Практика 2 — контролируемые эксперименты по обучению PandaPickCube

Промежуточный проект курса Physical AI (Яндекс Практикум).

- **Студент:** Магомедов Эдуард, группа М8О-409Б-23, МАИ
- **E-mail обучения:** kunageroagnus@yandex.ru
- **Репозиторий:** https://github.com/EATSLEEPSESH/ap-physicalai-practicum-2

## Задача

Среда `PandaPickCube` (MuJoCo Playground `playground[learning]==0.1.0`): робот-манипулятор Panda
должен захватить куб и доставить его в целевую точку. Обучение — PPO (RSL-RL 3.x, JAX/MJX).
Для каждого запуска зафиксированы настройки, финальный `mean_reward`, время обучения,
кривая обучения (TensorBoard), success rate (SR) на 10 эпизодах инференса и поведение политики.

## Условия запусков

Обучение на GPU: Windows 11, 12 логических ядер CPU, NVIDIA GeForce RTX 5060 Ti 16 ГБ.
Все запуски: **4096 параллельных сред**, `seed=1`, `episode_length=150`, `save_interval=50`,
`max_iters=1001` (для `max_iters_500` — 500), политика `[512, 256, 128]`, ELU, PPO
(`num_steps_per_env=40`, 4 эпохи, 8 мини-батчей, `gamma=0.97`, `lam=0.95`, `entropy_coef=0.01`,
`desired_kl=0.01`). Инференс: 10 эпизодов, `seed=42`, порог успеха 0.05 м, порог захвата
куба выше 0.2 м, видео 760 кадров 25 fps.

Окружение: Python 3.12.13, `mujoco==3.5.0`, `mujoco-mjx==3.5.0`, `numpy==2.2.6`,
`playground[learning]==0.1.0`, `jax==0.12.1`, `jaxlib==0.12.1` с CUDA-13 плагином
`jax-windows-gpu` (неофициальные Windows-колёса), `torch==2.14.1+cu130`.
В `train.py` и `inference.py` импорт `torch` стоит **до** `jax`: на Windows иначе конфликтуют
cuDNN-DLL JAX и PyTorch.

## Результаты экспериментов

| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Δ mean_reward | Δ SR | Время | Поведение |
|---|---|---|---|---:|---|---:|---:|---|
| baseline | — | `train.py --exp_name baseline` | 1361.17 | 10/10 | — | — | 68.9 мин | захватывает куб, поднимает и доставляет к цели |
| max_iters_500 | — | `train.py --max_iters 500 --exp_name max_iters_500` | 1218.93 | 8/10 | −142.24 (−10.5 %) | −2/10 | 42.2 мин | захват 10/10, доставка 8/10; 2 недолёта 0.070 и 0.097 м |
| box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` | `experiments/box_target_strong/train.py` | 1182.21 | 0/10 | −178.96 (−13.2 %) | −10/10 | 80.0 мин | опускает гриппер к кубу, но не захватывает и не поднимает |
| qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `experiments/qpos_strong/train.py` | 4534.08 | 0/10 | +3172.91 (+233.1 %) | −10/10 | 67.9 мин | стоит неподвижно в стартовой позе |
| box_target_weak (свой) | `env_cfg.reward_config.scales.box_target = 4.0` | `experiments/box_target_weak/train.py` | 993.13 | 10/10 | −368.04 (−27.0 %) | 0 | 80.0 мин | захватывает куб, поднимает и доставляет к цели, как baseline |

Средняя награда на инференсе по дефолтной функции награды: baseline 1495.26, max_iters_500 1397.23,
box_target_strong 704.35, qpos_strong 106.65, box_target_weak 1402.68.

Примечание: baseline был прерван на 991-й итерации и докатан с `model_950.pt` до итерации 1000;
время 68.9 мин включает повтор 41 итерации, финальный чекпоинт — `model_1000.pt`.
Тренировочный `mean_reward` в опытах с изменёнными весами считается по разным функциям награды
и не сравним напрямую между запусками; SR и инференсная награда считаются по единой дефолтной
функции и сравнимы.

### Самостоятельный эксперимент: `box_target_weak`

- **Гипотеза (до запуска):** уменьшение веса основной компоненты `box_target` с 8.0 до 4.0
  снизит `mean_reward` относительно baseline и не улучшит SR; метрики должны двигаться
  согласованно вниз или остаться около baseline.
- **Результат:** `mean_reward = 993.13` (−368.04, −27.0 % к baseline), `SR = 10/10`
  (как baseline), время 79.98 мин, инференсная награда 1402.68; поведение — стабильный
  захват и доставка куба во всех 10 эпизодах (расстояния 0.006–0.034 м).
- **Вывод:** гипотеза подтвердилась по направлению `mean_reward` (снижение на 27.0 %) и по
  отсутствию улучшения SR (10/10 = 10/10). При этом SR не упал: умеренное ослабление веса
  основной компоненты не мешает решению задачи, в отличие от усиления `box_target` до 40.0
  (SR 0/10).

## Материалы

- `report/` — отчёт в DOCX и PDF
- `plots/training_curves_main.png` — кривые `mean_reward` четырёх сопоставимых запусков
- `plots/training_curves_all.png` — кривые всех запусков, включая `qpos_strong`
- `plots/reward_components.png` — компоненты `box_target` и `robot_target_qpos`
- `plots/behavior_frames.png` — кадры инференса по всем запускам
- `experiments/` — точные версии `train.py` для трёх экспериментов с весами награды
- `logs/<exp>/` — `config.json`, TensorBoard event-файл, финальный чекпоинт,
  `inference.mp4`, `train.log`, `inference.log` (для baseline также `train_resume.log`)

## Воспроизведение

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python train.py --exp_name baseline --num_envs 4096 --max_iters 1001
python train.py --max_iters 500 --exp_name max_iters_500 --num_envs 4096

# box_target_strong: env_cfg.reward_config.scales.box_target = 40.0
python experiments/box_target_strong/train.py --exp_name box_target_strong --num_envs 4096 --max_iters 1001

# qpos_strong: env_cfg.reward_config.scales.robot_target_qpos = 30.0
python experiments/qpos_strong/train.py --exp_name qpos_strong --num_envs 4096 --max_iters 1001

# box_target_weak: env_cfg.reward_config.scales.box_target = 4.0
python experiments/box_target_weak/train.py --exp_name box_target_weak --num_envs 4096 --max_iters 1001

python inference.py --checkpoint logs/<exp>/model_<last>.pt --episodes 10 \
    --record logs/<exp>/inference.mp4 --device cuda:0
```

TensorBoard:

```bash
tensorboard --logdir logs
```
