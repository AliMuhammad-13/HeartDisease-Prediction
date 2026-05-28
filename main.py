import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


# ========== PART 1: TRAIN AND IMPROVE MODEL ==========
print("="*50)
print("HEART DISEASE PREDICTION SYSTEM")
print("="*50)

# Load the dataset
data = pd.read_csv(r'C:\Users\alimu\Desktop\Codes\heart\data\heart.csv')

# Convert categorical data
data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})
data['family_history'] = data['family_history'].map({'Yes': 1, 'No': 0})
data['smoking'] = data['smoking'].map({'Yes': 1, 'No': 0})
data['alcohol_consumption'] = data['alcohol_consumption'].map({'Yes': 1, 'No': 0})

# Convert physical_activity
pa_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
data['physical_activity'] = data['physical_activity'].map(pa_mapping)

# Convert target
data['disease'] = data['disease'].map({'Yes': 1, 'No': 0})

# Drop patient_id
data = data.drop('patient_id', axis=1)

# Separate features and target
x = data.drop("disease", axis=1)
y = data["disease"]

# Feature scaling
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# Split the data
x_train, x_test, y_train, y_test = train_test_split(
    x_scaled, y, test_size=0.2, random_state=42
)

# Train best model (Random Forest)
best_model = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=2, random_state=42)
best_model.fit(x_train, y_train)

# Evaluate
predictions = best_model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6,5))

plt.imshow(cm)

plt.title("Confusion Matrix")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm[0])):
        plt.text(j, i, cm[i][j], ha='center', va='center')

plt.show()

#actual vs predicted graph

plt.figure(figsize=(8,6))

plt.scatter(range(len(y_test)), y_test, label="Actual")
plt.scatter(range(len(predictions)), predictions, label="Predicted")

plt.xlabel("Patients")
plt.ylabel("Disease")

plt.title("Actual vs Predicted")

plt.legend()

plt.show()




# Show feature importance
feature_importance = pd.DataFrame({
    'feature': x.columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n Top 5 Most Important Features:")
print(feature_importance.head(5))

# Feature Importance Graph
plt.figure(figsize=(10,6))

plt.barh(feature_importance['feature'], feature_importance['importance'])

plt.xlabel("Importance")
plt.ylabel("Features")

plt.title("Feature Importance in Heart Disease Prediction")

plt.show()

plt.figure(figsize=(8,6))

plt.scatter(range(len(y_test)), y_test, label="Actual")
plt.scatter(range(len(predictions)), predictions, label="Predicted")

plt.xlabel("Patients")
plt.ylabel("Disease")

plt.title("Actual vs Predicted")

plt.legend()

plt.show()

# ========== PART 2: PREDICTION FUNCTION ==========
def predict_heart_disease(patient_data):
    """
    Predict if a patient has heart disease
    
    Parameters:
    - patient_data: dictionary with patient symptoms
    
    Returns:
    - prediction: 0 (No Disease) or 1 (Disease)
    - probability: confidence percentage
    """
    
    # Create a dataframe from input
    input_df = pd.DataFrame([patient_data])
    
    # Convert categorical variables
    input_df['gender'] = input_df['gender'].map({'Male': 1, 'Female': 0})
    input_df['family_history'] = input_df['family_history'].map({'Yes': 1, 'No': 0})
    input_df['smoking'] = input_df['smoking'].map({'Yes': 1, 'No': 0})
    input_df['alcohol_consumption'] = input_df['alcohol_consumption'].map({'Yes': 1, 'No': 0})
    
    # Convert physical activity
    pa_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    input_df['physical_activity'] = input_df['physical_activity'].map(pa_mapping)
    
    # Ensure we have all features in correct order
    input_df = input_df[x.columns]  # Use same columns as training
    
    # Scale the features
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = best_model.predict(input_scaled)[0]
    probability = best_model.predict_proba(input_scaled)[0]
    
    return prediction, probability

# ========== PART 3: MAKE PREDICTIONS ==========
# Example 1: High-risk patient
high_risk_patient = {
    'age': 65,
    'gender': 'Male',
    'glucose_mg_dl': 150,
    'cholesterol_mg_dl': 280,
    'systolic_bp': 160,
    'diastolic_bp': 95,
    'bmi': 32,
    'heart_rate': 95,
    'smoking': 'Yes',
    'alcohol_consumption': 'Yes',
    'physical_activity': 'Low',
    'family_history': 'Yes'
}

# Example 2: Low-risk patient
low_risk_patient = {
    'age': 28,
    'gender': 'Female',
    'glucose_mg_dl': 90,
    'cholesterol_mg_dl': 170,
    'systolic_bp': 110,
    'diastolic_bp': 70,
    'bmi': 22,
    'heart_rate': 72,
    'smoking': 'No',
    'alcohol_consumption': 'No',
    'physical_activity': 'High',
    'family_history': 'No'
}

print("\n" + "="*50)
print("🔬 PREDICTION EXAMPLES")
print("="*50)

# Test predictions
for patient, risk_level in [(high_risk_patient, "HIGH RISK"), (low_risk_patient, "LOW RISK")]:
    pred, prob = predict_heart_disease(patient)
    
    print(f"\n{risk_level} Patient:")
    print(f"  Age: {patient['age']}, Gender: {patient['gender']}")
    print(f"  Prediction: {'⚠️ HAS Heart Disease' if pred == 1 else 'NO Heart Disease'}")
    print(f"  Confidence: {max(prob)*100:.1f}%")
    print(f"  Probability of Disease: {prob[1]*100:.1f}%")

# ========== PART 4: INTERACTIVE PREDICTION (OPTIONAL) ==========
print("\n" + "="*50)
print("💊 TRY YOUR OWN SYMPTOMS")
print("="*50)

def get_user_input():
    """Get symptoms from user input"""
    print("\nPlease enter your health information:")
    
    patient = {}
    patient['age'] = int(input("Age: "))
    patient['gender'] = input("Gender (Male/Female): ")
    patient['glucose_mg_dl'] = float(input("Glucose level (mg/dL, normal 70-100): "))
    patient['cholesterol_mg_dl'] = float(input("Cholesterol level (mg/dL, normal <200): "))
    patient['systolic_bp'] = float(input("Systolic BP (top number, normal <120): "))
    patient['diastolic_bp'] = float(input("Diastolic BP (bottom number, normal <80): "))
    patient['bmi'] = float(input("BMI (normal 18.5-24.9): "))
    patient['heart_rate'] = int(input("Heart rate (bpm, normal 60-100): "))
    patient['smoking'] = input("Do you smoke? (Yes/No): ")
    patient['alcohol_consumption'] = input("Do you drink alcohol? (Yes/No): ")
    patient['physical_activity'] = input("Physical activity level (Low/Medium/High): ")
    patient['family_history'] = input("Family history of heart disease? (Yes/No): ")
    
    return patient

# Ask if user wants to try their own symptoms
try:
    choice = input("\nDo you want to predict for yourself? (yes/no): ").lower()
    if choice == 'yes':
        user_patient = get_user_input()
        pred, prob = predict_heart_disease(user_patient)
        
        print("\n" + "="*50)
        print("🔍 YOUR PREDICTION RESULT")
        print("="*50)
        
        if pred == 1:
            print(f" HIGH RISK: You show signs of heart disease")
            print(f"Confidence: {prob[1]*100:.1f}%")
            print(" Recommendation: Please consult a doctor immediately!")
        else:
            print(f"LOW RISK: You don't show signs of heart disease")
            print(f"Confidence: {prob[0]*100:.1f}%")
            print("Recommendation: Maintain healthy habits and regular checkups!")
        
        print(f"\n Detailed Analysis:")
        print(f"   Probability of Disease: {prob[1]*100:.1f}%")
        print(f"   Probability of No Disease: {prob[0]*100:.1f}%")
except:
    print("\nSkipping interactive prediction...")

print("\n" + "="*50)
print("🏁 Program Complete!")
print("="*50)