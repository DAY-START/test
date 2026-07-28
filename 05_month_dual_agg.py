import json
from collections import defaultdict
import pandas as pd

# 全路径适配你的整套项目目录
INPUT_FILE = r"D:\study\test1\daily_gcs_index.csv"
INPUT_FEATURE = r"D:\study\test1\segment_tfidf_corpus.jsonl"
OUT_PATH = r"D:\study\test1"

# ========== 口径1：按月对单新闻GCS求均值，附带每月有效新闻量 ==========
df_news = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
df_news["date"] = pd.to_datetime(df_news["date"])
df_news["month"] = df_news["date"].dt.to_period("M")

df_avg_month = df_news.groupby("month").agg(
    gcs_base=("gcs_base", "mean"),
    gcs_tfidf_weighted=("gcs_tfidf_weighted", "mean"),
    valid_news_count=("gcs_base", "count")
).reset_index()
df_avg_month["month"] = df_avg_month["month"].dt.to_timestamp()
df_avg_month.to_csv(f"{OUT_PATH}/month_news_avg_gcs.csv", index=False, encoding="utf-8-sig")
print("✅ 输出文件：month_news_avg_gcs.csv（月度新闻均值口径）")

# ========== 口径2：全月GPU/CPU词汇、TF-IDF总量汇总重算GCS ==========
month_agg = defaultdict(lambda: {
    "gpu_cnt_sum": 0,
    "cpu_cnt_sum": 0,
    "gpu_tfidf_sum": 0.0,
    "cpu_tfidf_sum": 0.0
})

with open(INPUT_FEATURE, "r", encoding="utf-8-sig") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        dt = pd.to_datetime(item["date"])
        m_key = dt.to_period("M")

        # 累加词频总数
        gpu_total_count = item["gpu_word_count"]
        cpu_total_count = item["cpu_word_count"]
        month_agg[m_key]["gpu_cnt_sum"] += gpu_total_count
        month_agg[m_key]["cpu_cnt_sum"] += cpu_total_count

        # 大小写兼容匹配TF-IDF，适配03输出字段 text_tfidf_weight
        gpu_hit_words = item["gpu_words_list"]
        cpu_hit_words = item["cpu_words_list"]
        tfidf_dict = item["text_tfidf_weight"]
        tfidf_lower = {k.lower(): v for k, v in tfidf_dict.items()}

        total_gpu_tf = 0.0
        total_cpu_tf = 0.0
        for word in gpu_hit_words:
            total_gpu_tf += tfidf_lower.get(word.lower(), 0.0)
        for word in cpu_hit_words:
            total_cpu_tf += tfidf_lower.get(word.lower(), 0.0)

        month_agg[m_key]["gpu_tfidf_sum"] += total_gpu_tf
        month_agg[m_key]["cpu_tfidf_sum"] += total_cpu_tf

# 批量计算月度总词量GCS
final_list = []
for month_period, agg_data in month_agg.items():
    gpu_sum_c = agg_data["gpu_cnt_sum"]
    cpu_sum_c = agg_data["cpu_cnt_sum"]
    gpu_sum_tf = agg_data["gpu_tfidf_sum"]
    cpu_sum_tf = agg_data["cpu_tfidf_sum"]

    # 分母判空防止除0
    cnt_total = gpu_sum_c + cpu_sum_c
    gcs_base_month = (gpu_sum_c - cpu_sum_c) / cnt_total if cnt_total > 0 else None

    tf_total = gpu_sum_tf + cpu_sum_tf
    gcs_tf_month = (gpu_sum_tf - cpu_sum_tf) / tf_total if tf_total > 1e-8 else None

    final_list.append({
        "month": month_period.to_timestamp(),
        "gcs_base": gcs_base_month,
        "gcs_tfidf_weighted": gcs_tf_month
    })

df_total_agg = pd.DataFrame(final_list)
df_total_agg.to_csv(f"{OUT_PATH}/month_total_agg_gcs.csv", index=False, encoding="utf-8-sig")
print("✅ 输出文件：month_total_agg_gcs.csv（月度全词汇聚合口径）")

print("\n===== 05_month_dual_agg 双口径聚合全部执行完成 =====")
print("1. month_news_avg_gcs.csv：推荐用于06绘图，附带每月有效新闻数")
print("2. month_total_agg_gcs.csv：全月词量汇总口径，用于稳健性检验")