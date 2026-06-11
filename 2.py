import re
import csv
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN


class ParseLog:

    # Список ключевых слов для поиска ошибок в логах
    error_list = ['error', 'fail', 'exception', 'false positive', 'crash', 'warning']

    def __init__(self):
        """
        Сюда накапливаются все найденные записи об ошибках
        """
        self.result = []

    def parse_log(self, path: str):
        """
        Читает лог-файл и извлекает строки содержащие ключевые слова из error_list.
        Из каждой такой строки парсит: дату, время, тип ошибки и остальной текст.
        Результат накапливается в self.result.
        """
        with open(path, 'r') as f:
            content = f.readlines()

            for line in content:
                line = line.strip().lower()
                for r in self.error_list:
                    if r in line:
                        # Ищем временну́ю метку формата [YY-MM-DD HH:MM:SS.mmm]
                        res = re.search(r'\[\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+\]', line)
                        if res:
                            pos = res.start()
                            self.result.append({
                                # Вырезаем дату
                                'Date': line[pos + 1:][:8],
                                # Вырезаем время
                                'Time error': line[pos + 10:][:12],
                                # Тип ошибки — то ключевое слово, по которому нашли строку
                                'Type error': r,
                                # Всё остальное после временно́й метки — текст сообщения
                                'Info': line[pos:][23 + 1:],
                            })

    def save_parse_log_to_csv(self, path: str):
        """
        Сохраняет self.result в CSV-файл с разделителем ';'.
        utf-8-sig нужен чтобы Excel корректно открывал кириллицу.
        """
        with open(path, mode='w', encoding='utf-8-sig', newline='') as file:
            fieldnames = ["Date", "Time error", "Type error", "Info"]
            writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=';')
            writer.writeheader()
            writer.writerows(self.result)

        
    def max_count_error(self, path):
        """
        Строит столбиковую диаграмму: какие типы ошибок встречаются чаще всего.
        Читает CSV, считает количество каждого значения в колонке 'Type error'.
        """
        df = pd.read_csv(path, sep=";")
        # value_counts() возвращает Series: тип ошибки → количество, отсортировано по убыванию
        counts = df['Type error'].value_counts()
        counts.plot(kind='bar', color='b')

        plt.title('Самые частые ошибки')
        plt.xlabel('Ошибки')
        plt.ylabel('Количество ошибок')
        plt.grid(True)
        plt.show()

    def count_times_error(self, path):
        """
        Строит линейный график: количество ошибок по временны́м интервалам.
        Группирует записи по 15-минутным окнам и считает сколько ошибок в каждом.
        """
        df = pd.read_csv(path, sep=";")
        # Преобразуем строки в объекты времени — нужно для resample
        df['Time error'] = pd.to_datetime(df['Time error'], format="%H:%M:%S.%f")

        # resample работает только если время стоит в индексе
        df = df.set_index('Time error')
        # Считаем количество строк в каждом 15-минутном окне
        counts = df.resample('15min').size()

        plt.figure(figsize=(15, 5))
        plt.plot(counts.index, counts.values)
        plt.title("Количество ошибок за N времени")
        plt.xlabel('Время')
        plt.ylabel('Ошибки')
        plt.show()

    def cluster_error(self, path):
        """
        Кластеризует сообщения об ошибках по смысловой схожести текста.
        Использует TF-IDF для векторизации текста и DBSCAN для кластеризации.
        Выводит в консоль найденные кластеры и входящие в них сообщения.
        Кластер -1 означает выбросы — сообщения не похожие ни на что другое.
        """
        df = pd.read_csv(path, sep=";")

        # TF-IDF превращает каждое сообщение в вектор весов слов
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(df['Info'])
        dbscan = DBSCAN(eps=0.5, min_samples=3, metric="cosine")
        labels = dbscan.fit_predict(X)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        df['cluster'] = labels

        for cluster_id in sorted(set(labels)):
            print(f"\n=== Кластер {cluster_id} ===")
            cluster_texts = df[df["cluster"] == cluster_id]["Info"]
            for text in cluster_texts:
                print("-", text)


audio = ParseLog()
audio.parse_log("audio.log")
audio.save_parse_log_to_csv("test1.csv")
audio.max_count_error("test1.csv")
audio.count_times_error("test1.csv")
audio.cluster_error("test1.csv")