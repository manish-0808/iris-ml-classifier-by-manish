import numpy as np
import pandas as pd

# NumPy array
numbers = np.array([10, 20, 30, 40, 50])

print("NumPy Array:", numbers)
print("Array Average:", np.mean(numbers))

# Pandas DataFrame
data = {
    "Name": ["Aman", "Rahul", "Manish"],
    "Marks": [80, 85, 90]
}

df = pd.DataFrame(data)

print("\nStudent Data:")
print(df)