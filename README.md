# Loan approval prediction

[Data / Данные](https://www.kaggle.com/competitions/playground-series-s4e10/data)

How well can a model rank loan applications by approval probability?

Насколько хорошо модель ранжирует заявки по вероятности одобрения?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · ROC AUC 0.948542

The wide boosting model ranked first on validation. The export keeps probabilities. The confusion matrix describes only one cutoff. This exercise models historical labels and is unsuitable for lending decisions.

Лучший результат валидации показал бустинг wide. В файл записаны вероятности. Матрица ошибок описывает один порог. Это учебный прогноз исторических меток, применять его для выдачи кредитов нельзя.

| Validation / Валидация | ROC AUC |
| --- | ---: |
| baseline | 0.500000 |
| linear | 0.896879 |
| only_person_age | 0.527669 |
| only_person_income | 0.709158 |
| only_person_home_ownership | 0.678463 |
| only_person_emp_length | 0.584458 |
| only_loan_intent | 0.589701 |
| only_loan_grade | 0.762912 |
| only_loan_amnt | 0.621592 |
| only_loan_int_rate | 0.767047 |
| only_loan_percent_income | 0.740173 |
| only_cb_person_default_on_file | 0.596975 |
| only_cb_person_cred_hist_length | 0.516435 |
| only_burden | 0.744716 |
| only_income_left | 0.729593 |
| only_interest | 0.697287 |
| only_cost_ratio | 0.808705 |
| tree4 | 0.893752 |
| tree8 | 0.919840 |
| tree14 | 0.916098 |
| extra | 0.931188 |
| small | 0.941747 |
| medium | 0.952823 |
| wide | 0.956393 |
| slow | 0.953718 |
| reduced | 0.950599 |
| pair | 0.953763 |
| three | 0.952428 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
