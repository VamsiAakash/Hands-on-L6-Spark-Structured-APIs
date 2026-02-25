from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, rank, hour, desc
from pyspark.sql.window import Window

spark = SparkSession.builder.appName("MusicAnalysis").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

logs = spark.read.csv("listening_logs.csv", header=True, inferSchema=True)
metadata = spark.read.csv("songs_metadata.csv", header=True, inferSchema=True)
joined = logs.join(metadata, on="song_id", how="inner")

print("\n========== Task 1: User Favorite Genres ==========")
genre_counts = joined.groupBy("user_id", "genre").agg(count("*").alias("play_count"))
window_user = Window.partitionBy("user_id").orderBy(desc("play_count"))
user_fav_genre = genre_counts.withColumn("rank", rank().over(window_user)).filter(col("rank") == 1).select("user_id", col("genre").alias("favorite_genre"), "play_count").orderBy("user_id")
user_fav_genre.show(20, truncate=False)
user_fav_genre.coalesce(1).write.mode("overwrite").csv("outputs/task1_user_favorite_genres", header=True)

print("\n========== Task 2: Average Listen Time per Song ==========")
avg_listen = joined.groupBy("song_id", "title", "artist").agg(avg("duration_sec").alias("avg_duration_sec")).orderBy(desc("avg_duration_sec"))
avg_listen.show(20, truncate=False)
avg_listen.coalesce(1).write.mode("overwrite").csv("outputs/task2_avg_listen_time", header=True)

print("\n========== Task 3: Genre Loyalty Scores - Top 10 ==========")
total_plays = joined.groupBy("user_id").agg(count("*").alias("total_plays"))
top_genre_plays = joined.groupBy("user_id", "genre").agg(count("*").alias("top_genre_plays"))
window_loyalty = Window.partitionBy("user_id").orderBy(desc("top_genre_plays"))
top_genre_per_user = top_genre_plays.withColumn("rank", rank().over(window_loyalty)).filter(col("rank") == 1).select("user_id", col("genre").alias("top_genre"), "top_genre_plays")
loyalty_df = top_genre_per_user.join(total_plays, on="user_id").withColumn("loyalty_score", (col("top_genre_plays") / col("total_plays")).cast("double")).orderBy(desc("loyalty_score")).limit(10).select("user_id", "top_genre", "total_plays", "top_genre_plays", "loyalty_score")
loyalty_df.show(10, truncate=False)
loyalty_df.coalesce(1).write.mode("overwrite").csv("outputs/task3_genre_loyalty_top10", header=True)

print("\n========== Task 4: Night Owl Listeners (12 AM - 5 AM) ==========")
night_owls = logs.withColumn("hour", hour(col("timestamp"))).filter((col("hour") >= 0) & (col("hour") < 5)).groupBy("user_id").agg(count("*").alias("night_sessions")).orderBy(desc("night_sessions"))
night_owls.show(20, truncate=False)
night_owls.coalesce(1).write.mode("overwrite").csv("outputs/task4_night_owl_listeners", header=True)

print("\n✅  All tasks complete. Results saved to outputs/")
spark.stop()
