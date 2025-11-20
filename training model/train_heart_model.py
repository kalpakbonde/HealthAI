import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Step 1: Create a Synthetic Dataset with Validations
def create_synthetic_dataset(num_samples=10000):
    """
    Generates a synthetic dataset for heart disease diagnosis with validations.
    """
    np.random.seed(42)  # For reproducibility
    
    # Generate random data for each feature with realistic validations
    age = np.random.randint(18, 80, num_samples)  # Age between 18 and 80
    gender = np.random.randint(0, 2, num_samples)  # 0 = Female, 1 = Male
    chest_pain = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    family_history = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    shortness_of_breath = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    diabetes = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    high_blood_pressure = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    smoking = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    
    # Add validations to make the data more realistic
    # Rule 1: Older age increases the likelihood of heart disease
    age_effect = np.where(age > 50, 1, 0)
    
    # Rule 2: Family history increases the likelihood of heart disease
    family_history_effect = np.where(family_history == 1, 1, 0)
    
    # Rule 3: Smoking increases the likelihood of heart disease
    smoking_effect = np.where(smoking == 1, 1, 0)
    
    # Rule 4: High blood pressure increases the likelihood of heart disease
    high_blood_pressure_effect = np.where(high_blood_pressure == 1, 1, 0)
    
    # Rule 5: Diabetes increases the likelihood of heart disease
    diabetes_effect = np.where(diabetes == 1, 1, 0)
    
    # Rule 6: Chest pain and shortness of breath increase the likelihood of heart disease
    symptoms_effect = (chest_pain + shortness_of_breath) > 1
    
    # Generate the target variable (outcome) based on the rules
    outcome = (
        (age_effect == 1) |
        (family_history_effect == 1) |
        (smoking_effect == 1) |
        (high_blood_pressure_effect == 1) |
        (diabetes_effect == 1) |
        (symptoms_effect == 1)
    ).astype(int)
    
    # Create a DataFrame
    data = pd.DataFrame({
        'age': age,
        'gender': gender,
        'chest_pain': chest_pain,
        'family_history': family_history,
        'shortness_of_breath': shortness_of_breath,
        'diabetes': diabetes,
        'high_blood_pressure': high_blood_pressure,
        'smoking': smoking,
        'outcome': outcome
    })
    
    return data

# Step 2: Preprocess the Data
def preprocess_data(data):
    """
    Preprocesses the dataset for training.
    """
    # Separate features and target
    X = data.drop('outcome', axis=1)
    y = data['outcome']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the numerical features
    heart_scaler = StandardScaler()
    X_train = heart_scaler.fit_transform(X_train)
    X_test = heart_scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, heart_scaler

# Step 3: Train the Model
def train_model(X_train, y_train):
    """
    Trains a Logistic Regression model.
    """
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model

# Step 4: Save the Model, Scaler, and Dataset
def save_artifacts(model, heart_scaler, data):
    """
    Saves the trained model, scaler, and dataset to disk.
    """
    # Save the model
    with open('heart_model.pkl', 'wb') as file:
        pickle.dump(model, file)
    
    # Save the scaler
    with open('heart_scaler.pkl', 'wb') as file:
        pickle.dump(heart_scaler, file)
    
    # Save the dataset as a CSV file
    data.to_csv('heart_dataset.csv', index=False)
    
    print("Model, heart_scaler, and dataset saved successfully!")

# Step 5: Main Function
def main():
    # Step 1: Create a synthetic dataset with 10,000 samples
    print("Creating synthetic dataset with 10,000 samples...")
    data = create_synthetic_dataset(num_samples=10000)
    print("Dataset created with 10,000 samples.")
    
    # Step 2: Preprocess the data
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, heart_scaler = preprocess_data(data)
    
    # Step 3: Train the model
    print("Training the model...")
    model = train_model(X_train, y_train)
    
    # Step 4: Save the model, heart_scaler, and dataset
    print("Saving the model, heart_scaler, and dataset...")
    save_artifacts(model, heart_scaler, data)
    
    # Step 5: Evaluate the model (optional)
    print("Evaluating the model...")
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()