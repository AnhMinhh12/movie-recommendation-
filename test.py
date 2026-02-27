import dill

with open('movie_recommender_2.pkl', 'rb') as f:
    recommender = dill.load(f)

# Xem kiểu dữ liệu
print("Type:", type(recommender))

# Nếu object có thuộc tính df (DataFrame)
if hasattr(recommender, 'df'):
    df = recommender.df
    print("\nCác cột trong DataFrame:")
    print(df.columns.tolist())
    print("\nSố dòng:", len(df))
    print("\n5 dòng đầu:")
    print(df.head())
else:
    print("\nAttributes:", dir(recommender))