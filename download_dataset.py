
from sklearn.datasets import fetch_california_housing

# Download the dataset
housing = fetch_california_housing(
    as_frame=True,
    data_home="./data"
)

# Convert dataset to DataFrame
df = housing.frame

# Save dataset as CSV
df.to_csv("data/california_housing.csv", index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())
