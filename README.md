# Методы оптимизации

Три лабораторные работы по линейному и смешанно-целочисленному программированию.
Автор: Артём Малышев, Б24-517.

Индивидуальные параметры: N = 11, Q = 1 (Б24-517), Y = 26.
Вариант V = 1 + ((17·11 + 7·1 + 26) mod 20) = 1; seed = 10111.

| Каталог | Лабораторная работа | Отчёт |
|---|---|---|
| `Lab1` | План производства: 5 продуктов, 4 станка | [PDF](Lab1/Lab1-report.pdf) |
| `Lab2` | Транспортная задача: 4 склада, 6 магазинов | [PDF](Lab2/report.pdf) |
| `Lab3` | Размещение складов: 6 кандидатов, 8 клиентов | [PDF](Lab3/report.pdf) |

Установка из корня проекта, Python 3.13.14:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Запуск всех лабораторных:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Отдельная работа запускается командой `.\.venv\Scripts\python.exe Lab1\main.py`
(аналогично для `Lab2` и `Lab3`). Состав результатов и экспериментов описан
в README каждой работы. Итоговые отчёты — `Lab1/Lab1-report.pdf`, `Lab2/report.pdf`,
`Lab3/report.pdf`.

Для повторной сборки PDF нужны Tectonic и шрифт Times New Roman.
Tectonic должен быть доступен в PATH; путь к исполняемому файлу можно
передать параметром `-TectonicPath`:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build_reports.ps1
```

