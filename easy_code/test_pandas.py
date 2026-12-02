import pandas as pd
import io
import re

# Исходные данные (模拟CSV文件内容)
csv_data = """Name,Sex,Age,PassengerId,Pclass
Kelly; Mr. James,male,34.5,892,3
Wilkes; Mrs. James (Ellen Needs),female,47.0,893,3
Myles; Mr. Thomas Francis,male,62.0,894,2
Wirz; Mr. Albert,male,27.0,895,3
Hirvonen; Mrs. Alexander (Helga E Lindqvist),female,22.0,896,3
Svensson; Mr. Johan Cervin,male,14.0,897,3
Connolly; Miss. Kate,female,30.0,898,3
Caldwell; Mr. Albert Francis,male,26.0,899,2
Abraham; Mrs. Joseph (Sophie Halaut Easu),female,18.0,900,3
Davies; Mr. John Samuel,male,21.0,901,3"""

# Загрузка данных (读取数据)
df = pd.read_csv(io.StringIO(csv_data))

# 7) Средний возраст людей
# (计算平均年龄)
print("--- 7) Средний возраст ---")
print(df['Age'].mean())

# 8) Количество людей, плывших третьим классом (Pclass == 3)
# (统计Pclass为3的人数)
print("\n--- 8) Количество людей в 3 классе ---")
print((df['Pclass'] == 3).sum(), "человек")

# 9) Список имен женщин и их очистка
# (提取女性名字，并用正则表达式清洗出括号里的真实名字)
print("\n--- 9) Женские имена ---")
females = df[df['Sex'] == 'female']['Name']
print("До очистки:")
for name in females:
    print(name)

print("\nПосле очистки:")
for name in females:
    # Поиск текста в скобках (正则匹配括号内的内容)
    match = re.search(r'\((.*?)\)', name)
    if match:
        print(match.group(1))
    else:
        print(name.split('; ')[1]) # Если нет скобок (如果没有括号)