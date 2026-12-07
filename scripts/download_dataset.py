from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=294)

print(type(dataset))

x= dataset.data.features
y=dataset.data.targets

print("Feature:",x.head())
print("Target:",y.head())

print("Feature Shape:",x.shape)
print("Target Shape:",y.shape)

print("Feature Types:",x.dtypes)
print("Target Types:",y.dtypes)

print("Feature Columns:",x.columns)
print("Target Columns:",y.columns)
