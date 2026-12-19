# ЛР №3. Artificial Bee Colony — функція Розенброка (варіант 2)

Мінімізація функції Розенброка (d = 10, x_i ∈ [-2.048; 2.048]) неперервним алгоритмом ABC.
Досліджено частку onlooker-бджіл (25 / 50 / 75 %), агресивніше правило ймовірностей вибору
джерел (softmax), вплив параметра limit, чутливість до ініціалізації та порівняння з PSO з ЛР №2.

## Запуск

```bash
pip install -r requirements.txt
python main.py --mode demo          # один прогін classic і softmax (seed = 42)
python main.py --mode experiments   # серії E0–E3 по 30 прогонів -> results/
python main.py --mode plots         # графіки -> outputs/ (після experiments)
python main.py --mode all           # усе разом
```

## Файли

| Файл | Призначення |
|---|---|
| `abc_alg.py` | функція Розенброка, `ABCConfig`, алгоритм `abc()`, правила ймовірностей |
| `pso.py` | PSO з ЛР №2 (для порівняння) |
| `demo.py` | демонстраційний прогін і знайдений розв'язок |
| `experiments.py` | E0 (limit), E1 (частка onlooker × ймовірності), E2 (ініціалізація), E3 (PSO) |
| `plots.py` | збіжність, boxplot, різноманіття, ймовірності, зріз функції, траєкторії джерел |
| `outputs/` | згенеровані графіки |
| `results/summary.csv` | зведена таблиця результатів |
