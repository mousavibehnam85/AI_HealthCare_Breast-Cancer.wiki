Welcome to the AI_HealthCare_Breast-Cancer wiki!

# Tissue Data is used from website below for diagnosis of cancer

### Breast Cancer Data acquired from Wisconsin
# https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

import pandas as pd
<img width="1006" alt="Screenshot 2024-02-13 at 10 23 11 AM" src="https://github.com/mousavibehnam85/AI_HealthCare_Breast-Cancer/assets/154640858/f753b3f9-d883-42f1-8bad-0ea692064787">

# Load the first few rows to inspect the file structure
df = pd.read_csv('wdbc.data', delimiter=',', header=None, nrows=569)  # Adjust delimiter as needed
print(df.head())

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

#  'df' is your DataFrame after loading the Excel file
#df = pd.read_table('wdbc.data', delimiter=',', header=None)  # Use '\s+' for spaces, and \t for tabular data

# Separate features and target
X = df.drop(df.columns[[0, 1]], axis=1)
y = df[df.columns[1]].replace({'B': 0, 'M': 1})

# Encode the categorical target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Split data into training, validation, and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Define the neural network model
model = Sequential([
    Dense(64, input_shape=(X_train_scaled.shape[1],), activation='relu'),
    Dense(32, activation='relu'),
    Dense(8, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')  # Output layer
])


model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#Train the model
model.fit(X_train_scaled, y_train, validation_split=0.1, epochs=50, batch_size=32)

#Evaluate the model on the test set
test_loss, test_acc = model.evaluate(X_test_scaled, y_test)
print(f'Test Accuracy: {test_acc}')


#Compile the model
<img width="1069" alt="Screenshot 2024-02-13 at 10 24 00 AM" src="https://github.com/mousavibehnam85/AI_HealthCare_Breast-Cancer/assets/154640858/efadc0a3-063a-469e-9c54-d05d23a226bb">

# Using Decision Tree


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load your data

#Assign column names if needed
column_names = ['ID', 'Diagnosis'] + [f'Feature_{i}' for i in range(1, 31)]
df.columns = column_names

#Drop 'ID', encode 'Diagnosis', separate features and target
X = df.drop(['ID', 'Diagnosis'], axis=1)
y = df['Diagnosis'].replace({'B': 0, 'M': 1})

#Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Initialize and train the Decision Tree Classifier
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

#Make predictions and evaluate the model
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.3f}')

<img width="1012" alt="Screenshot 2024-02-13 at 10 27 40 AM" src="https://github.com/mousavibehnam85/AI_HealthCare_Breast-Cancer/assets/154640858/59e22f90-b1d5-4009-9083-195e765bbadc">

# Using XGBBooster

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Data is loaded
X = df.drop(df.columns[[0, 1]], axis=1)
y = df[df.columns[1]].replace({'B': 0, 'M': 1})

#Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Initialize and train the XGBoost Classifier
xgb_clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_clf.fit(X_train, y_train)

#Make predictions and evaluate the model
y_pred = xgb_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
<img width="1014" alt="Screenshot 2024-02-13 at 10 28 58 AM" src="https://github.com/mousavibehnam85/AI_HealthCare_Breast-Cancer/assets/154640858/4f67ab9f-c056-4af9-99ae-560f705592ed">




