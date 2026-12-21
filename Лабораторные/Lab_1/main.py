import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
pd.set_option("display.precision", 2)

# Чтение данных
data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

# Первые 5 строк
print("Первые 5 строк:")
print(data.head(5))

# Описательная статистика
print("\nОписательная статистика:")
print(data.describe())

# Пример фильтрации: пассажиры из Cherbourg с Fare > 200
print("\nПассажиры из Cherbourg с Fare > 200:")
print(data[(data['Embarked'] == 'C') & (data['Fare'] > 200)].head())

# Сортировка по Fare по убыванию
print("\nОтсортировано по Fare:")
print(
    data[(data['Embarked'] == 'C') & (data['Fare'] > 200)]
    .sort_values(by='Fare', ascending=False)
    .head()
)

# Добавление признака Age_category
def age_category(age):
    '''
    < 30 -> 1
    >= 30, < 55 -> 2
    >= 55 -> 3
    '''
    if pd.isna(age):
        return np.nan
    if age < 30:
        return 1
    elif age < 55:
        return 2
    else:
        return 3

data['Age_category'] = data['Age'].apply(age_category)

# 1. Сколько мужчин / женщин было на борту?
print("\n1. Количество мужчин и женщин:")
sex_counts = data['Sex'].value_counts()
print(sex_counts)
print(f"Мужчин: {sex_counts.get('male', 0)}")
print(f"Женщин: {sex_counts.get('female', 0)}")

# 2. Распределение Pclass. Отдельно для мужчин и женщин
print("\n2. Распределение Pclass:")
print(data['Pclass'].value_counts().sort_index())

print("\nPclass по полу:")
print(pd.crosstab(data['Pclass'], data['Sex']))

second_class = data[data['Pclass'] == 2]
print(f"\nВсего во 2 классе: {len(second_class)}")
print("Во 2 классе по полу:")
print(second_class['Sex'].value_counts())

# 3. Медиана и стандартное отклонение Fare
print("\n3. Медиана и стандартное отклонение Fare:")
fare_median = data['Fare'].median()
fare_std = data['Fare'].std()
print(f"Медиана Fare: {fare_median:.2f}")
print(f"Стандартное отклонение Fare: {fare_std:.2f}")

# 4. Средний возраст выживших и умерших
print("\n4. Средний возраст выживших и умерших:")
mean_age_survived = data[data['Survived'] == 1]['Age'].mean()
mean_age_died = data[data['Survived'] == 0]['Age'].mean()
print(f"Средний возраст выживших: {mean_age_survived:.2f}")
print(f"Средний возраст умерших: {mean_age_died:.2f}")

# 5. Доля выживших среди молодых (<30) и пожилых (>60)
print("\n5. Доля выживших среди молодых и пожилых:")
young = data[data['Age'] < 30]
old = data[data['Age'] > 60]

young_surv = young['Survived'].mean() * 100
old_surv = old['Survived'].mean() * 100

print(f"Моложе 30 лет: {young_surv:.1f}%")
print(f"Старше 60 лет: {old_surv:.1f}%")

# 6. Доля выживших среди мужчин и женщин
print("\n6. Доля выживших по полу:")
surv_by_sex = data.groupby('Sex')['Survived'].mean() * 100
print(surv_by_sex.round(1))

# 7. Самое популярное мужское имя
print("\n7. Самое популярное мужское имя:")
male_names = data[data['Sex'] == 'male']['Name']

# Из строки вида "Braund, Mr. Owen Harris" берём первое слово после титула
first_names = male_names.str.extract(r'\.\s+([A-Za-z]+)')[0]
print(first_names.value_counts().head(10))

# 8. Средний возраст мужчин / женщин в зависимости от Pclass
print("\n8. Средний возраст по Pclass и полу:")
mean_age_by_pclass_sex = data.pivot_table(
    index='Pclass',
    columns='Sex',
    values='Age',
    aggfunc='mean'
)
print(mean_age_by_pclass_sex.round(2))

print("\nСредний возраст по Pclass:")
mean_age_by_pclass = data.groupby('Pclass')['Age'].mean()
print(mean_age_by_pclass.round(2))