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

## Результаты экспериментов

| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Δ mean_reward | Δ SR | Время | Поведение |
|---|---|---|---|---:|---|---:|---:|---|
| baseline | — | `python train.py --exp_name baseline` | 454.31 | 0/10 | — | — | 46.45 мин | подходит к кубу, касается, не поднимает и не несёт к цели |
| max_iters_500 | — | `python train.py --max_iters 500 --exp_name max_iters_500` | 451.16 | 0/10 | −3.15 (−0.7 %) | 0 | 24.77 мин | как baseline; финальные расстояния 0.23–0.59 м |
| box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` | `python train.py --exp_name box_target_strong` | 609.70 | 0/10 | +155.39 (+34.2 %) | 0 | 45.38 мин | подходит к кубу, касается; захвата и переноса нет |
| qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python train.py --exp_name qpos_strong` | 4476.84 | 0/10 | +4022.53 (+885.2 %) | 0 | 40.43 мин | стоит неподвижно в стартовой позе, к кубу не подходит |
| box_target_weak (свой) | `env_cfg.reward_config.scales.box_target = 4.0` | `python train.py --exp_name box_target_weak` | 444.22 | 0/10 | −10.09 (−2.2 %) | 0 | 41.32 мин | подходит к кубу, касается, не поднимает и не несёт к цели |

Средняя награда на инференсе по дефолтной функции награды: baseline 403.09, max_iters_500 423.60,
box_target_strong 331.23, qpos_strong 107.51, box_target_weak 438.53.

### Самостоятельный эксперимент: `box_target_weak`

- **Гипотеза (до запуска):** уменьшение веса основной компоненты `box_target` с 8.0 до 4.0
  снизит `mean_reward` относительно baseline и не улучшит SR; метрики должны двигаться
  согласованно вниз или остаться около baseline, так как меняется основная, а не
  вспомогательная компонента награды.
- **Результат:** `mean_reward = 444.22` (−2.2 % к baseline), `SR = 0/10`, поведение — подход
  и касание куба без захвата; `mean_reward` подтверждён по направлению (эффект слабый,
  в пределах стохастики RL), SR — частично (сохранение уровня 0/10 при нижней границе шкалы).
- **Вывод:** метрики согласованы; уменьшение веса основной компоненты не улучшает результат.

## Ограничение стенда (важно)

Обучение выполнено на нативном Windows на CPU: CUDA-плагин JAX под Windows недоступен,
Docker/WSL и права администратора отсутствуют. Функция `default_num_envs()` выбирает
**64 среды** на CPU вместо **4096** на GPU (Colab T4), поэтому бюджет одного запуска —
64 × 40 × 1001 ≈ 2.56 млн шагов, примерно в 64 раза меньше GPU-конфигурации.
При таком бюджете ни один запуск не освоил полный цикл «подойти — схватить — поднять — донести»:
куб не поднимался выше порога захвата 0.2 м, поэтому **SR у всех пяти моделей равен 0/10**.
Числа и поведение сохранены и проанализированы как есть; для получения ненулевого SR
запуски нужно повторить на GPU (Colab T4, 4096 сред).

## Материалы

- `report/` — отчёт в DOCX и PDF (текущая версия)
- `plots/training_curves_main.png` — кривые `mean_reward` четырёх сопоставимых запусков
- `plots/training_curves_all.png` — кривые всех запусков, включая `qpos_strong`
- `plots/reward_components.png` — компоненты `box_target` и `robot_target_qpos`
- `plots/behavior_frames.png` — кадры инференса по всем запускам
- `experiments/` — точные версии `train.py` для трёх экспериментов с весами награды
- `logs/<exp>/` — `config.json`, TensorBoard event-файл, финальный чекпоинт,
  `inference.mp4`, `train.log`, `inference.log`

## Воспроизведение

```bash
python train.py --exp_name baseline
python train.py --max_iters 500 --exp_name max_iters_500

# box_target_strong: env_cfg.reward_config.scales.box_target = 40.0
python train.py --exp_name box_target_strong

# qpos_strong: env_cfg.reward_config.scales.robot_target_qpos = 30.0
python train.py --exp_name qpos_strong

# box_target_weak: env_cfg.reward_config.scales.box_target = 4.0
python train.py --exp_name box_target_weak

python inference.py --checkpoint logs/<exp>/model_<last>.pt --episodes 10 --record logs/<exp>/inference.mp4
```

Версии окружения: Python 3.12.13, `mujoco==3.5.0`, `mujoco-mjx==3.5.0`, `jax==0.6.2`,
`jaxlib==0.6.2`, `numpy==2.2.6`, `torch==2.16.0+cpu`, `playground[learning]==0.1.0`.
Во всех запусках: `seed=1`, `save_interval=50`, 64 среды, 1001 итерация (кроме `max_iters_500` — 500).

TensorBoard:

```bash
tensorboard --logdir logs
```
