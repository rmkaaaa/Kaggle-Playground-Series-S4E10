from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
target, key = 'loan_status', 'id'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Check template order | Порядок строк шаблона
submission = pd.read_csv('data/sample_submission.csv')
assert submission.columns[1]==target and len(submission)==len(test)
assert test.id.equals(submission.id)
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = train[target].astype(int)
print(y.dtype)
# %% Fix the sampling scheme | Схема разбиения
def split(rows,seed):
    return train_test_split(rows,test_size=.2,random_state=seed,stratify=y.loc[rows])
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training targets | Распределение цели
print(y.loc[fit].value_counts(normalize=True))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target])
future = raw.index[len(train):]
x = raw.copy()
print(x.shape)
# %% Derive burden | Новый признак — долговая нагрузка
x['burden'] = x.loan_amnt/x.person_income.clip(lower=1)
print('Missing',x.loc[fit,'burden'].isna().sum())
# %% Derive income_left | Новый признак — остаток дохода
x['income_left'] = x.person_income-x.loan_amnt
print('Missing',x.loc[fit,'income_left'].isna().sum())
# %% Derive interest | Новый признак — сумма процентов
x['interest'] = x.loan_amnt*x.loan_int_rate/100
print('Missing',x.loc[fit,'interest'].isna().sum())
# %% Derive cost_ratio | Новый признак — проценты к доходу
x['cost_ratio'] = x.interest/x.person_income.clip(lower=1)
print('Missing',x.loc[fit,'cost_ratio'].isna().sum())
# %% Derive history_share | Новый признак — доля кредитной истории
x['history_share'] = x.cb_person_cred_hist_length/x.person_age.clip(lower=1)
print('Missing',x.loc[fit,'history_share'].isna().sum())
# %% Derive work_share | Новый признак — доля стажа
x['work_share'] = x.person_emp_length/x.person_age.clip(lower=1)
print('Missing',x.loc[fit,'work_share'].isna().sum())
# %% Derive tenure_gap | Новый признак — возраст минус стаж
x['tenure_gap'] = x.person_age-x.person_emp_length
print('Missing',x.loc[fit,'tenure_gap'].isna().sum())
# %% Derive rounding | Новый признак — расхождение долей
x['rounding'] = x.burden-x.loan_percent_income
print('Missing',x.loc[fit,'rounding'].isna().sum())
# %% Derive grade_intent | Новый признак — грейд и цель
x['grade_intent'] = x.loan_grade+'_'+x.loan_intent
print('Missing',x.loc[fit,'grade_intent'].isna().sum())
# %% Derive intent_home | Новый признак — цель и жильё
x['intent_home'] = x.loan_intent+'_'+x.person_home_ownership
print('Missing',x.loc[fit,'intent_home'].isna().sum())
# %% Derive grade_home | Новый признак — грейд и жильё
x['grade_home'] = x.loan_grade+'_'+x.person_home_ownership
print('Missing',x.loc[fit,'grade_home'].isna().sum())
# %% Derive age_flag | Новый признак — крайние значения возраста
x['age_flag'] = (x.person_age>90).astype(int)
print('Missing',x.loc[fit,'age_flag'].isna().sum())
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(float).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return roc_auc_score(y.loc[rows],p)
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    model.fit(frame.loc[rows,columns],labels)
    return model.predict_proba(frame.loc[dest,columns])[:,1]

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyClassifier())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)))
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeClassifier(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test person_age alone | Отдельный признак person_age
probe('person_age')
# %% Test person_income alone | Отдельный признак person_income
probe('person_income')
# %% Test person_home_ownership alone | Отдельный признак person_home_ownership
probe('person_home_ownership')
# %% Test person_emp_length alone | Отдельный признак person_emp_length
probe('person_emp_length')
# %% Test loan_intent alone | Отдельный признак loan_intent
probe('loan_intent')
# %% Test loan_grade alone | Отдельный признак loan_grade
probe('loan_grade')
# %% Test loan_amnt alone | Отдельный признак loan_amnt
probe('loan_amnt')
# %% Test loan_int_rate alone | Отдельный признак loan_int_rate
probe('loan_int_rate')
# %% Test loan_percent_income alone | Отдельный признак loan_percent_income
probe('loan_percent_income')
# %% Test cb_person_default_on_file alone | Отдельный признак cb_person_default_on_file
probe('cb_person_default_on_file')
# %% Test cb_person_cred_hist_length alone | Отдельный признак cb_person_cred_hist_length
probe('cb_person_cred_hist_length')
# %% Test burden alone | Отдельный признак burden
probe('burden')
# %% Test income_left alone | Отдельный признак income_left
probe('income_left')
# %% Test interest alone | Отдельный признак interest
probe('interest')
# %% Test cost_ratio alone | Отдельный признак cost_ratio
probe('cost_ratio')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeClassifier(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeClassifier(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeClassifier(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Remove age and tenure | Без возраста и стажа
run('reduced',boost(),X.columns.drop(['person_age','person_emp_length','tenure_gap','work_share','age_flag','history_share']))
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = max([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print(confusion_matrix(y.loc[rows],p>=.5))
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = test_p
submission.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
