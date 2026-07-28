import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 路径匹配项目目录
INPUT_CSV = r"D:\study\test1\month_news_avg_gcs.csv"
OUT_PDF = r"D:\study\test1\gcs_monthly_time_trend.pdf"

# 全局字体适配英文期刊，兼容负号
plt.rcParams["font.family"] = ["Arial", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def plot_gcs_trend():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    df["month"] = pd.to_datetime(df["month"])
    df = df.sort_values("month").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    # 实线：词频GCS，虚线：TF-IDF加权GCS
    ax.plot(df["month"], df["gcs_base"], color="#1f77b4", linewidth=1.6, linestyle="-", label="GCS Base (Word Frequency)")
    ax.plot(df["month"], df["gcs_tfidf_weighted"], color="#ff7f0e", linewidth=1.6, linestyle="--", label="GCS TF-IDF Weighted")

    # 中性参考线 y=0
    ax.axhline(y=0, color="gray", linestyle=":", linewidth=1)

    # X轴年份刻度优化，3个月小刻度
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(interval=3))

    ax.set_xlabel("Year-Month", fontsize=11)
    ax.set_ylabel("Monthly Average GCSt Index", fontsize=11)
    ax.set_title("Time Variation of Monthly GPU-CPU Competition Index (2018–2023)", fontsize=12)
    ax.legend(loc="best", frameon=False, fontsize=10)

    plt.tight_layout()
    plt.savefig(OUT_PDF, format="pdf", bbox_inches="tight")
    plt.show()
    print(f"SCI时序绘图完成，矢量PDF保存路径：{OUT_PDF}")

if __name__ == "__main__":
    plot_gcs_trend()