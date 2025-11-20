import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pickle

# Step 1: Create a Synthetic Dataset with Validations
def create_synthetic_dataset(num_samples=10000):
    """
    Generates a synthetic dataset for diabetes diagnosis with validations.
    """
    np.random.seed(42)  # For reproducibility
    
    # Generate random data for each feature with realistic validations
    frequent_urination = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    weight_loss = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    blurred_vision = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    slow_healing = np.random.randint(0, 2, num_samples)  # 0 = No, 1 = Yes
    gender = np.random.randint(0, 2, num_samples)  # 0 = Female, 1 = Male
    age = np.random.randint(18, 80, num_samples)  # Age between 18 and 80
    glucose = np.random.randint(70, 200, num_samples)  # Glucose level between 70 and 200 mg/dL
    bmi = np.random.uniform(18.5, 40.0, num_samples)  # BMI between 18.5 and 40.0
    
    # Add validations to make the data more realistic
    # Rule 1: Higher glucose levels increase the likelihood of diabetes
    glucose_effect = np.where(glucose > 140, 1, 0)
    
    # Rule 2: Higher BMI increases the likelihood of diabetes
    bmi_effect = np.where(bmi > 30, 1, 0)
    
    # Rule 3: Older age increases the likelihood of diabetes
    age_effect = np.where(age > 50, 1, 0)
    
    # Rule 4: Symptoms like frequent urination, weight loss, etc., increase the likelihood
    symptoms_effect = (frequent_urination + weight_loss + blurred_vision + slow_healing) > 2
    
    # Generate the target variable (outcome) based on the rules
    outcome = (
        (glucose_effect == 1) |
        (bmi_effect == 1) |
        (age_effect == 1) |
        (symptoms_effect == 1)
    ).astype(int)
    
    # Create a DataFrame
    data = pd.DataFrame({
        'frequent_urination': frequent_urination,
        'weight_loss': weight_loss,
        'blurred_vision': blurred_vision,
        'slow_healing': slow_healing,
        'gender': gender,
        'age': age,
        'glucose': glucose,
        'bmi': bmi,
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
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

# Step 3: Train the Model
def train_model(X_train, y_train):
    """
    Trains a Logistic Regression model.
    """
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model

# Step 4: Save the Model, Scaler, and Dataset
def save_artifacts(model, scaler, data):
    """
    Saves the trained model, scaler, and dataset to disk.
    """
    # Save the model
    with open('diabetes_model.pkl', 'wb') as file:
        pickle.dump(model, file)
    
    # Save the scaler
    with open('scaler.pkl', 'wb') as file:
        pickle.dump(scaler, file)
    
    # Save the dataset as a CSV file
    data.to_csv('diabetes_dataset.csv', index=False)
    
    print("Model, scaler, and dataset saved successfully!")

# Step 5: Main Function
def main():
    # Step 1: Create a synthetic dataset with 10,000 samples
    print("Creating synthetic dataset with 10,000 samples...")
    data = create_synthetic_dataset(num_samples=10000)
    print("Dataset created with 10,000 samples.")
    
    # Step 2: Preprocess the data
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data)
    
    # Step 3: Train the model
    print("Training the model...")
    model = train_model(X_train, y_train)
    
    # Step 4: Save the model, scaler, and dataset
    print("Saving the model, scaler, and dataset...")
    save_artifacts(model, scaler, data)
    
    # Step 5: Evaluate the model (optional)
    print("Evaluating the model...")
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()