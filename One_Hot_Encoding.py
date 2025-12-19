import pandas as pd

# Example categorical data
data = pd.DataFrame({
    'Color': ['Red', 'Blue', 'Green', 'Red', 'Blue']
})

# One-hot encode
one_hot = pd.get_dummies(data['Color'])

print(one_hot)
