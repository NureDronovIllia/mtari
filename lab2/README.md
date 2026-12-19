# ЛР №2. Particle Swarm Optimization — функція Розенброка (варіант 2)

Мінімізація функції Розенброка (d = 10, x_i ∈ [-2.048; 2.048]) алгоритмом PSO
з топологіями gbest та lbest (кільце), різними схемами інерції ω(t), обмеженням швидкості v_max.

## Запуск

```bash
pip install -r requirements.txt
python main.py --mode demo          # один прогін gbest і lbest (seed = 42)
python main.py --mode experiments   # серії E1–E3 по 30 прогонів -> results/
python main.py --mode plots         # графіки, траєкторії, GIF -> outputs/
python main.py --mode all           # усе разом
```

## Файли

| Файл | Призначення |
|---|---|
| `pso.py` | функція Розенброка, `PSOConfig`, алгоритм `pso()` |
| `demo.py` | демонстраційний прогін і знайдений розв'язок |
| `experiments.py` | серії експериментів E1 (топологія), E2 (інерція), E3 (ініціалізація) |
| `plots.py` | збіжність, boxplot, різноманіття, зріз функції, траєкторії, анімація |
| `outputs/` | згенеровані графіки та `pso_animation.gif` |
| `results/summary.csv` | зведена таблиця результатів |
